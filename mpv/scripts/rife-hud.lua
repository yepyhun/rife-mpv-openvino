-- On-screen adaptive pre-buffer HUD for native OpenVINO AI RIFE playback.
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
local forced_start = false
local play_now_bound = false
local timer = nil
local applied_target = tonumber(opts.target_buf) or 25
local display_target = applied_target

local function compute_target_buf(speed, rendered_sec, remaining_sec, cfg, speed_ready)
    local init_buf = tonumber(cfg.target_buf) or 25
    if cfg.explicit_buf then
        return init_buf, false
    end
    if speed_ready == false then
        return init_buf, false
    end
    if not rendered_sec or rendered_sec < 6.0 or not speed or speed <= 0 then
        return init_buf, false
    end

    local min_buf = tonumber(cfg.min_buf) or 20
    local max_buf = tonumber(cfg.max_buf) or 240
    local max_wait = tonumber(cfg.max_wait) or 240
    local margin = 15
    local rem = (remaining_sec and remaining_sec > 0) and remaining_sec or 1440

    local raw_target
    if speed >= 1.05 then
        raw_target = min_buf
    else
        raw_target = math.ceil(rem * math.max(0.0, 1.0 - speed) + margin - 1e-9)
    end

    local wall_cap = math.floor(max_wait * speed + 1e-9)
    local upper = math.min(max_buf, wall_cap)
    if rem > 0 then
        upper = math.min(upper, math.ceil(rem))
    end
    upper = math.max(1, upper)
    local lower = math.min(min_buf, upper)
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
    if started or forced_start then
        remove_play_now_binding()
        return
    end
    forced_start = true
    remove_play_now_binding()
    mp.set_property_number("cache-pause-wait", 0)
    mp.set_property_bool("pause", false)
    mp.osd_message("AI RIFE — Starting playback now...", 1.5)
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

local function tick()
    local pfc = mp.get_property_bool("paused-for-cache", false)
    local pos = mp.get_property_number("time-pos", 0) or 0
    local cache_dur = mp.get_property_number("demuxer-cache-duration", 0) or 0
    local st = read_status()

    if not started and not pfc and pos > 0.3 then
        started = true
        remove_play_now_binding()
        mp.set_property_number("cache-pause-wait", 3)
        local res_txt = (st and st.res) or "1080p"
        local fps_txt = (st and st.fps_label) or "40fps"
        local div_txt = (fps_txt == "30fps") and "4:1" or "3:1"
        local mode_txt = (st and st.hybrid) and " Hybrid" or ""
        mp.osd_message(
            string.format("AI RIFE %s%s (Native %s • %s) [k: Menu | Alt+f: Toggle]", fps_txt, mode_txt, res_txt, div_txt),
            3.0
        )
        if timer then
            timer:kill()
            timer = nil
        end
        return
    end

    if not started then
        if forced_start then
            return
        end

        local cfg = {
            target_buf = tonumber(opts.target_buf) or 25,
            min_buf = (st and tonumber(st.min_buf)) or tonumber(opts.min_buf) or 20,
            max_buf = (st and tonumber(st.max_buf)) or tonumber(opts.max_buf) or 240,
            max_wait = (st and tonumber(st.max_wait)) or tonumber(opts.max_wait) or 240,
            explicit_buf = opts.explicit_buf or (st and st.explicit_buf == true) or false,
        }

        if st then
            local new_target, adapted = compute_target_buf(
                st.speed,
                st.rendered_sec,
                st.remaining_sec,
                cfg,
                st.speed_ready
            )
            if adapted then
                display_target = new_target
                if math.abs(new_target - applied_target) >= 2
                    or (new_target <= cfg.min_buf and applied_target > cfg.min_buf)
                    or (new_target <= cache_dur and applied_target > cache_dur)
                then
                    applied_target = new_target
                    mp.set_property_number("cache-pause-wait", new_target)
                end
            else
                display_target = cfg.target_buf
            end
        end

        local target = math.max(1, display_target)
        local pct = math.min(100, math.floor((cache_dur / target) * 100 + 0.5))
        local speed_val = (st and tonumber(st.speed)) or 0
        local spd = (speed_val > 0) and string.format(" • %.2fx", speed_val) or ""
        local eta_txt = format_eta(math.max(0, target - cache_dur), speed_val)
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
    end
end

mp.add_forced_key_binding("SPACE", "rife_play_now", play_now)
play_now_bound = true

timer = mp.add_periodic_timer(0.5, tick)
mp.register_event("file-loaded", tick)
mp.register_event("shutdown", remove_play_now_binding)
