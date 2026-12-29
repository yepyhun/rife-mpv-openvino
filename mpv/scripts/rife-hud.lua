-- On-screen adaptive pre-buffer & persistent rebuffer HUD for native OpenVINO AI RIFE playback.
-- Loaded ONLY via `--script=...` by rife-anime-play; never affects normal mpv.

local mp = require 'mp'
local options = require 'mp.options'
local utils = require 'mp.utils'

local opts = {
    status_file = "",
    target_buf = 25,
    min_buf = 20,
    max_buf = 240,
    max_wait = 240,
    explicit_buf = false,
}
options.read_options(opts, "rife_hud")

local started = false
local forced_resume = false
local initial_forced = false
local play_now_bound = false
local timer = nil
local timer_interval = nil
local last_pfc = nil
local rebuf_times = {}
local applied_target = tonumber(opts.target_buf) or 25
local display_target = applied_target

local tick

local function set_timer_interval(interval)
    if timer and timer_interval == interval then
        return
    end
    if timer then
        timer:kill()
        timer = nil
    end
    timer_interval = interval
    if interval and interval > 0 then
        timer = mp.add_periodic_timer(interval, tick)
    end
end

local function apply_cache_wait(val)
    applied_target = val
    mp.set_property_number("cache-pause-wait", val)
end

local function prune_rebuf_times(now)
    local kept = {}
    for i = 1, #rebuf_times do
        if (now - rebuf_times[i]) <= 300.0 then
            kept[#kept + 1] = rebuf_times[i]
        end
    end
    rebuf_times = kept
end

local function get_escalate_penalty(now)
    prune_rebuf_times(now)
    return math.min(0.10, 0.04 * math.max(0, #rebuf_times - 1))
end

local function get_effective_speed(st)
    if not st then
        return 0
    end
    local sp = tonumber(st.speed) or 0
    local ss = tonumber(st.speed_safe)
    if ss and ss > 0 then
        if sp > 0 then
            return math.min(sp, ss)
        end
        return ss
    end
    return sp
end

local function get_calc_speed(s_eff, now)
    if not s_eff or s_eff <= 0 then
        return 0
    end
    return math.max(0.10, s_eff - get_escalate_penalty(now))
end

local function get_rem_play(st, pos)
    local total_dur = st and tonumber(st.remaining_sec) or nil
    if total_dur and total_dur > 0 then
        return math.max(0, total_dur - (pos or 0)), total_dur
    end
    return 1440, nil
end

local function is_near_eof(st, total_dur, rem_play, cache_dur)
    if st and st.eof == true then
        return true
    end
    if total_dur and total_dur > 0 and (rem_play <= 2.0 or cache_dur >= rem_play - 1.0) then
        return true
    end
    return false
end

local function build_cfg(st)
    local default_min = (st and st.fps_label == "30fps") and 14 or 20
    return {
        target_buf = tonumber(opts.target_buf) or 25,
        min_buf = (st and tonumber(st.min_buf)) or tonumber(opts.min_buf) or default_min,
        max_buf = (st and tonumber(st.max_buf)) or tonumber(opts.max_buf) or 240,
        max_wait = (st and tonumber(st.max_wait)) or tonumber(opts.max_wait) or 240,
        explicit_buf = opts.explicit_buf or (st and st.explicit_buf == true) or false,
    }
end

local function compute_target_buf(speed, rendered_sec, rem_play, cfg, speed_ready, is_rebuf)
    local init_buf = tonumber(cfg.target_buf) or 25
    local max_buf = tonumber(cfg.max_buf) or 240
    local max_wait = tonumber(cfg.max_wait) or 240

    local min_b, knee_b, fast_s, wait_cap, buf_cap
    if is_rebuf then
        if not speed or speed <= 0 then
            local fallback = 12
            if rem_play and rem_play > 0 then
                fallback = math.min(fallback, math.max(1, math.ceil(rem_play)))
            end
            return fallback, false
        end
        min_b = 12
        knee_b = 30
        fast_s = 1.25
        wait_cap = math.min(max_wait, 120)
        buf_cap = math.min(max_buf, 180)
    else
        if cfg.explicit_buf then
            return init_buf, false
        end
        if speed_ready == false then
            return init_buf, false
        end
        if not rendered_sec or rendered_sec < 6.0 or not speed or speed <= 0 then
            return init_buf, false
        end
        min_b = tonumber(cfg.min_buf) or 20
        knee_b = math.max(35, min_b)
        fast_s = 1.25
        wait_cap = max_wait
        buf_cap = max_buf
    end

    local rem = (rem_play and rem_play > 0) and rem_play or 1440
    local raw_target
    if speed >= fast_s then
        raw_target = min_b
    elseif speed >= 1.00 then
        raw_target = math.ceil(min_b + ((fast_s - speed) / (fast_s - 1.00)) * (knee_b - min_b) - 1e-9)
    else
        raw_target = math.ceil(rem * (1.0 - speed) + knee_b - 1e-9)
    end

    local wall_cap = math.floor(wait_cap * speed + 1e-9)
    local upper = math.min(buf_cap, wall_cap)
    if rem_play and rem_play > 0 then
        upper = math.min(upper, math.ceil(rem_play))
    end
    upper = math.max(1, upper)
    local lower = math.min(min_b, upper)
    local target = math.max(lower, math.min(upper, raw_target))
    return target, true
end

local function format_eta(rem_buf, speed)
    if not speed or speed <= 0.05 or not rem_buf or rem_buf <= 0.5 then
        return ""
    end
    local eta_sec = math.ceil(rem_buf / speed)
    if eta_sec >= 60 then
        local m = math.floor(eta_sec / 60)
        local s = eta_sec % 60
        return string.format(" • ETA ~%dm %02ds", m, s)
    end
    return string.format(" • ETA ~%ds", eta_sec)
end

local function remove_play_now_binding()
    if play_now_bound then
        mp.remove_key_binding("rife_play_now")
        play_now_bound = false
    end
end

local function play_now()
    local pfc = mp.get_property_bool("paused-for-cache", false)
    if (started and not pfc) or forced_resume then
        remove_play_now_binding()
        return
    end
    forced_resume = true
    if not started then
        initial_forced = true
    end
    remove_play_now_binding()
    apply_cache_wait(0)
    mp.set_property_bool("pause", false)
    if started then
        mp.osd_message("AI RIFE — Resuming playback now...", 1.5)
    else
        mp.osd_message("AI RIFE — Starting playback now...", 1.5)
    end
end

local function add_play_now_binding()
    if not play_now_bound then
        mp.add_forced_key_binding("SPACE", "rife_play_now", play_now)
        play_now_bound = true
    end
end

local function read_status()
    if opts.status_file == "" then
        return nil
    end
    local f = io.open(opts.status_file, "r")
    if not f then
        return nil
    end
    local raw = f:read("*a")
    f:close()
    if not raw or raw == "" then
        return nil
    end
    local ok, data = pcall(utils.parse_json, raw)
    if ok and type(data) == "table" then
        return data
    end
    return nil
end

local function show_rebuf_osd(st, cache_dur, target, s_eff)
    local t = math.max(1, target)
    local pct = math.min(100, math.floor((cache_dur / t) * 100 + 0.5))
    local spd = (s_eff > 0) and string.format(" • %.2fx", s_eff) or ""
    local eta_txt = format_eta(math.max(0, t - cache_dur), s_eff)
    local fps_txt = (st and st.fps_label) or "40fps"
    mp.osd_message(
        string.format(
            "AI RIFE %s — Rebuffering: %d%% (%.0f / %ds)%s%s [Space: Resume now]",
            fps_txt, pct, cache_dur, t, spd, eta_txt
        ),
        1.2
    )
end

local function on_pfc_change(_, val)
    local is_pfc = (val == true)
    local was_pfc = last_pfc
    last_pfc = is_pfc
    if was_pfc == nil then
        return
    end

    if not was_pfc and is_pfc then
        if not started then
            if not forced_resume and not initial_forced then
                add_play_now_binding()
                set_timer_interval(0.5)
            end
            return
        end

        local st = read_status()
        local pos = mp.get_property_number("time-pos", 0) or 0
        local cache_dur = mp.get_property_number("demuxer-cache-duration", 0) or 0
        local rem_play, total_dur = get_rem_play(st, pos)

        if st and st.eof == true then
            apply_cache_wait(0)
            remove_play_now_binding()
            set_timer_interval(nil)
            return
        end
        if is_near_eof(st, total_dur, rem_play, cache_dur) then
            apply_cache_wait(0)
            remove_play_now_binding()
            return
        end

        local now = mp.get_time()
        rebuf_times[#rebuf_times + 1] = now
        prune_rebuf_times(now)

        forced_resume = false
        local cfg = build_cfg(st)
        local s_eff = get_effective_speed(st)
        local s_calc = get_calc_speed(s_eff, now)
        local rebuf_target = compute_target_buf(
            s_calc,
            st and st.rendered_sec,
            rem_play,
            cfg,
            st and st.speed_ready,
            true
        )
        display_target = rebuf_target
        apply_cache_wait(rebuf_target)
        add_play_now_binding()
        set_timer_interval(0.5)
        show_rebuf_osd(st, cache_dur, rebuf_target, s_eff)
    elseif was_pfc and not is_pfc then
        remove_play_now_binding()
        forced_resume = false
        if started then
            local cache_dur = mp.get_property_number("demuxer-cache-duration", 0) or 0
            mp.osd_message(string.format("AI RIFE — Resumed (%.0fs buffered)", cache_dur), 2.0)
            local st = read_status()
            if st and st.eof == true then
                apply_cache_wait(0)
                set_timer_interval(nil)
            else
                set_timer_interval(1.5)
            end
        end
    end
end

tick = function()
    local pfc = mp.get_property_bool("paused-for-cache", false)
    local pos = mp.get_property_number("time-pos", 0) or 0
    local cache_dur = mp.get_property_number("demuxer-cache-duration", 0) or 0
    local st = read_status()
    local rem_play, total_dur = get_rem_play(st, pos)
    local now = mp.get_time()

    if st and st.eof == true then
        apply_cache_wait(0)
        remove_play_now_binding()
        if not started or pfc then
            mp.osd_message("", 0)
        end
        set_timer_interval(nil)
        return
    end

    local near_eof = is_near_eof(st, total_dur, rem_play, cache_dur)
    local cfg = build_cfg(st)
    local s_eff = get_effective_speed(st)
    local s_calc = get_calc_speed(s_eff, now)

    if not started and not pfc and pos > 0.3 then
        started = true
        forced_resume = false
        initial_forced = false
        remove_play_now_binding()
        if near_eof then
            apply_cache_wait(0)
        else
            local rebuf_target = compute_target_buf(
                s_calc,
                st and st.rendered_sec,
                rem_play,
                cfg,
                st and st.speed_ready,
                true
            )
            apply_cache_wait(rebuf_target)
        end
        local res_txt = (st and st.res) or "1080p"
        local fps_txt = (st and st.fps_label) or "40fps"
        local div_txt = (fps_txt == "30fps") and "4:1" or "3:1"
        local mode_txt = (st and st.hybrid) and " Hybrid" or ""
        mp.osd_message(
            string.format("AI RIFE %s%s (Native %s • %s) [k: Menu | Alt+f: Toggle]", fps_txt, mode_txt, res_txt, div_txt),
            3.0
        )
        set_timer_interval((cache_dur < 15) and 0.5 or 1.5)
        return
    end

    if not started then
        set_timer_interval(0.5)
        if near_eof then
            if applied_target ~= 0 then
                apply_cache_wait(0)
            end
            remove_play_now_binding()
            return
        end
        if forced_resume or initial_forced then
            return
        end

        if st then
            local new_target, adapted = compute_target_buf(
                s_calc,
                st.rendered_sec,
                rem_play,
                cfg,
                st.speed_ready,
                false
            )
            if adapted then
                display_target = new_target
                if math.abs(new_target - applied_target) >= 2
                    or (new_target <= cfg.min_buf and applied_target > cfg.min_buf)
                    or (new_target <= cache_dur and applied_target > cache_dur)
                then
                    apply_cache_wait(new_target)
                end
            else
                display_target = cfg.target_buf
            end
        end

        local target = math.max(1, display_target)
        local pct = math.min(100, math.floor((cache_dur / target) * 100 + 0.5))
        local spd = (s_eff > 0) and string.format(" • %.2fx", s_eff) or ""
        local eta_txt = format_eta(math.max(0, target - cache_dur), s_eff)
        local hf = (st and st.heavy_frames) or 0
        local sg = (st and st.sub_guards) or 0
        local guard_txt = ""
        if hf > 0 or sg > 0 then
            guard_txt = string.format(" • H:%d S:%d", hf, sg)
        end
        local res_txt = (st and st.res) or "1080p"
        local fps_txt = (st and st.fps_label) or "40fps"
        mp.osd_message(
            string.format(
                "AI RIFE %s (Native %s) — Buffer: %d%% (%.0f / %ds)%s%s%s [Space: Play now]",
                fps_txt, res_txt, pct, cache_dur, target, spd, eta_txt, guard_txt
            ),
            1.2
        )
        return
    end

    if pfc then
        set_timer_interval(0.5)
        if near_eof then
            if applied_target ~= 0 then
                apply_cache_wait(0)
            end
            remove_play_now_binding()
            mp.osd_message("", 0)
            return
        end
        if forced_resume then
            return
        end

        add_play_now_binding()
        local rebuf_target, adapted = compute_target_buf(
            s_calc,
            st and st.rendered_sec,
            rem_play,
            cfg,
            st and st.speed_ready,
            true
        )
        display_target = rebuf_target
        if adapted then
            if math.abs(rebuf_target - applied_target) >= 2
                or (rebuf_target <= 12 and applied_target > 12)
                or (rebuf_target <= cache_dur and applied_target > cache_dur)
            then
                apply_cache_wait(rebuf_target)
            end
        end
        show_rebuf_osd(st, cache_dur, rebuf_target, s_eff)
        return
    end

    remove_play_now_binding()
    set_timer_interval((cache_dur < 15) and 0.5 or 1.5)

    if near_eof then
        if applied_target ~= 0 then
            apply_cache_wait(0)
        end
        return
    end

    if mp.get_property_bool("pause", false) then
        return
    end

    local rebuf_target, adapted = compute_target_buf(
        s_calc,
        st and st.rendered_sec,
        rem_play,
        cfg,
        st and st.speed_ready,
        true
    )
    if adapted and math.abs(rebuf_target - applied_target) >= 3 then
        apply_cache_wait(rebuf_target)
    end
end

add_play_now_binding()
mp.observe_property("paused-for-cache", "bool", on_pfc_change)
set_timer_interval(0.5)
mp.register_event("file-loaded", tick)
mp.register_event("shutdown", function()
    remove_play_now_binding()
    set_timer_interval(nil)
end)
