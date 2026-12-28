-- On-screen pre-buffer HUD for native OpenVINO AI RIFE playback.
-- Loaded ONLY via `--script=...` by rife-anime-play; never affects normal mpv.

local mp = require 'mp'
local options = require 'mp.options'
local utils = require 'mp.utils'

local opts = {
    status_file = "",
    target_buf = 8,
}
options.read_options(opts, "rife_hud")

local started = false
local timer = nil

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
        local target = tonumber(opts.target_buf) or 10
        local pct = math.min(100, math.floor((cache_dur / math.max(1, target)) * 100 + 0.5))
        local spd = (st and st.speed and st.speed > 0) and string.format(" • %.2fx", st.speed) or ""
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
                "AI RIFE %s (Native %s) — Buffer: %d%% (%.0f / %ds)%s%s",
                fps_txt, res_txt, pct, cache_dur, target, spd, guard_txt
            ),
            1.2
        )
    end
end

timer = mp.add_periodic_timer(0.5, tick)
mp.register_event("file-loaded", tick)
