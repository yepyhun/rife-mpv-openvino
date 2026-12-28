-- OSD Shader & Native OpenVINO AI RIFE Controller for mpv
-- Controls (input.conf): k (menu), Shift+k (cycle shader), Alt+f (AI RIFE 40fps -> 30fps -> 24p)

local mp = require 'mp'
local options = require 'mp.options'
local utils = require 'mp.utils'
local has_input, input = pcall(require, 'mp.input')

local function resolve_rife_bin()
    local env_bin = os.getenv("RIFE_ANIME_PLAY_BIN")
    if env_bin and env_bin ~= "" then
        return env_bin
    end
    local home = os.getenv("HOME")
    if home and home ~= "" then
        local candidate = home .. "/.local/bin/rife-anime-play"
        local info = utils.file_info(candidate)
        if info and info.is_file then
            return candidate
        end
    end
    return "rife-anime-play"
end

local RIFE_BIN = resolve_rife_bin()
local MPV_BIN = os.getenv("RIFE_MPV_BIN") or "mpv"

local opts = {
    quiet = false,
    rife_meta = "",
    default_idx = 1,
}
options.read_options(opts, "shader_menu")

local presets = {
    {
        label = "CuNNy Fast (dp4a • zero oil-painting)",
        menu = "CuNNy Fast (dp4a)",
        short = "CuNNy Fast",
        shaders = {
            "~~/shaders/CuNNy-fast-SOFT-Q.glsl",
        },
        scale = "spline36",
        cscale = "spline36",
        dscale = "hermite",
    },
    {
        label = "CAS Sharp (~0.5ms • RIFE-friendly)",
        menu = "CAS Sharp (~0.5ms)",
        short = "CAS Sharp",
        shaders = {
            "~~/shaders/CAS-scaled.glsl",
        },
        scale = "spline36",
        cscale = "spline36",
        dscale = "hermite",
    },
    {
        label = "Anime4K Restore M (strong)",
        menu = "Anime4K Restore M",
        short = "Anime4K Restore M",
        shaders = {
            "~~/shaders/Anime4K_Clamp_Highlights.glsl",
            "~~/shaders/Anime4K_Restore_CNN_M.glsl",
        },
        scale = "spline36",
        cscale = "spline36",
        dscale = "hermite",
    },
    {
        label = "Clean HQ (shaders OFF)",
        menu = "Shaders OFF (HQ)",
        short = "Shaders OFF",
        shaders = {},
        scale = "ewa_lanczossharp",
        cscale = "ewa_lanczos",
        dscale = "hermite",
    },
}

local function resolve_existing_shaders(shader_list)
    local valid = {}
    local missing = {}
    for _, shader in ipairs(shader_list) do
        local expanded = mp.command_native({ "expand-path", shader })
        local info = expanded and utils.file_info(expanded)
        if info and info.is_file then
            table.insert(valid, shader)
        else
            table.insert(missing, shader)
        end
    end
    return valid, missing
end

local function clamp_preset_idx(val)
    local n = math.floor(tonumber(val) or 1)
    if n < 1 then
        return 1
    elseif n > #presets then
        return #presets
    end
    return n
end

local current_idx = clamp_preset_idx(opts.default_idx)
local rife_launching = false
local handoff_timer = nil
local handoff_path = nil

local function cleanup_handoff()
    if handoff_timer then
        handoff_timer:kill()
        handoff_timer = nil
    end
    if handoff_path then
        os.remove(handoff_path)
        handoff_path = nil
    end
end

local function read_json_file(path)
    if not path or path == "" then
        return nil
    end
    local f = io.open(path, "r")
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

local function is_pid_alive(p)
    if not p or tonumber(p) == nil or tonumber(p) <= 1 then
        return false
    end
    return utils.file_info("/proc/" .. tostring(math.floor(tonumber(p)))) ~= nil
end

mp.register_event("shutdown", cleanup_handoff)

local function is_rife_mode()
    return opts.rife_meta ~= nil and opts.rife_meta ~= ""
end

local function read_rife_meta()
    if not is_rife_mode() then
        return nil
    end
    local f = io.open(opts.rife_meta, "r")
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

local function get_active_fps_mode()
    if not is_rife_mode() then
        return "24"
    end
    local meta = read_rife_meta()
    local cur_fps = (meta and tonumber(meta.target_fps)) or 40
    if cur_fps == 30 then
        return "30"
    end
    return "40"
end

local function append_window_state_args(args, is_mpv_direct)
    local is_fs = mp.get_property_bool("fullscreen", false)
    local is_max = mp.get_property_bool("window-maximized", false)
    local is_ontop = mp.get_property_bool("ontop", false)

    if is_fs then
        table.insert(args, "--fullscreen")
    elseif is_max then
        table.insert(args, is_mpv_direct and "--window-maximized=yes" or "--window-maximized")
    else
        local ow = mp.get_property_number("osd-width", 0) or 0
        local oh = mp.get_property_number("osd-height", 0) or 0
        local hidpi = mp.get_property_number("display-hidpi-scale", 1.0) or 1.0
        if hidpi <= 0 then
            hidpi = 1.0
        end
        local lw = math.floor(ow / hidpi + 0.5)
        local lh = math.floor(oh / hidpi + 0.5)
        if lw >= 320 and lh >= 200 then
            local geom = string.format("%dx%d", lw, lh)
            table.insert(args, "--geometry=" .. geom)
            if is_mpv_direct then
                table.insert(args, "--autofit=" .. geom)
            end
        end
    end

    if is_ontop then
        table.insert(args, "--ontop")
    end
end

local function launch_rife(target_fps)
    if rife_launching then
        mp.osd_message("AI RIFE is already starting...", 2.0)
        return
    end

    local source, ref, ua, title, target_time
    local pid = mp.get_property_number("pid") or 0

    if is_rife_mode() then
        local meta = read_rife_meta()
        if not meta or not meta.source or meta.source == "" then
            mp.osd_message("Could not read original media source", 2.5)
            return
        end
        source = meta.source
        ref = meta.referrer or ""
        ua = meta.user_agent or ""
        title = meta.title or ""
        target_time = math.max(0, (tonumber(meta.start_offset) or 0) + (mp.get_property_number("time-pos", 0) or 0))
    else
        source = mp.get_property("path")
        if not source or source == "" or source == "-" then
            mp.osd_message("AI RIFE cannot be started for this source", 2.5)
            return
        end
        local fps = mp.get_property_number("container-fps") or 0
        if fps >= target_fps - 1 then
            mp.osd_message(string.format("Already %.0f fps — AI RIFE not needed", fps), 2.5)
            return
        end
        ref = mp.get_property("referrer") or ""
        ua = mp.get_property("user-agent") or ""
        title = mp.get_property("force-media-title") or mp.get_property("media-title") or ""
        target_time = mp.get_property_number("time-pos", 0) or 0
    end

    cleanup_handoff()
    local was_paused = mp.get_property_bool("pause", false)
    local t_start = mp.get_time()
    handoff_path = string.format("/tmp/rife-handoff-%d-%d.json", pid, math.floor(t_start * 1000))
    os.remove(handoff_path)

    rife_launching = true
    local args = { RIFE_BIN, "--target-fps=" .. tostring(target_fps), "--handoff-file=" .. handoff_path }
    if pid > 1 then
        table.insert(args, "--replace-pid=" .. tostring(pid))
    end
    if ref ~= "" then
        table.insert(args, "--referrer=" .. ref)
    end
    if ua ~= "" and not ua:match("^libmpv") and not ua:match("^mpv ") then
        table.insert(args, "--user-agent=" .. ua)
    end
    if title ~= "" then
        table.insert(args, "--title=" .. title)
    end
    if target_time >= 3.0 then
        table.insert(args, string.format("--start=%.3f", target_time))
    end
    append_window_state_args(args, false)
    table.insert(args, "--")
    table.insert(args, source)

    mp.set_property_bool("pause", true)
    mp.osd_message(
        string.format("Starting AI RIFE %dfps (Native)...", target_fps),
        15.0
    )

    local res = mp.command_native({ name = "subprocess", args = args, detach = true })
    if not res or (res.error_string and res.error_string ~= "") then
        cleanup_handoff()
        rife_launching = false
        mp.set_property_bool("pause", was_paused)
        mp.osd_message("AI RIFE failed to start: " .. ((res and res.error_string) or "spawn failed"), 4.0)
        return
    end

    local seen_pid = nil
    handoff_timer = mp.add_periodic_timer(0.25, function()
        local elapsed = mp.get_time() - t_start
        local st = read_json_file(handoff_path)
        if st then
            if st.pid then
                seen_pid = st.pid
            end
            if st.state == "ready" then
                cleanup_handoff()
                return
            elseif st.state == "error" then
                local reason = (st.reason and st.reason ~= "") and st.reason or "unknown error"
                cleanup_handoff()
                rife_launching = false
                mp.set_property_bool("pause", was_paused)
                mp.osd_message("AI RIFE failed: " .. reason, 4.5)
                return
            end
        end

        if seen_pid and not is_pid_alive(seen_pid) then
            cleanup_handoff()
            rife_launching = false
            mp.set_property_bool("pause", was_paused)
            mp.osd_message("AI RIFE exited unexpectedly during startup", 4.0)
            return
        end

        if (not seen_pid and elapsed >= 6.0) or elapsed >= 45.0 then
            cleanup_handoff()
            rife_launching = false
            mp.set_property_bool("pause", was_paused)
            mp.osd_message("AI RIFE startup timed out — try again", 4.0)
        end
    end)
end

local function switch_back_to_24p()
    if rife_launching then
        return
    end
    local meta = read_rife_meta()
    if not meta or not meta.source or meta.source == "" then
        mp.osd_message("Could not read original video source", 2.5)
        return
    end
    rife_launching = true
    local pos = mp.get_property_number("time-pos", 0) or 0
    local offset = tonumber(meta.start_offset) or 0
    local target_time = math.max(0, offset + pos)

    local args = { MPV_BIN, "--force-window=immediate" }
    if meta.referrer and meta.referrer ~= "" then
        table.insert(args, "--referrer=" .. meta.referrer)
    end
    if meta.user_agent and meta.user_agent ~= "" then
        table.insert(args, "--user-agent=" .. meta.user_agent)
    end
    if meta.title and meta.title ~= "" then
        table.insert(args, "--force-media-title=" .. meta.title)
    end
    if target_time >= 3.0 then
        table.insert(args, string.format("--start=%.3f", target_time))
    end
    append_window_state_args(args, true)
    table.insert(args, "--")
    table.insert(args, meta.source)

    mp.osd_message("Switching back to native 24p...", 2.0)
    local res = mp.command_native({ name = "subprocess", args = args, detach = true })
    if not res or (res.error_string and res.error_string ~= "") then
        rife_launching = false
        mp.osd_message("Failed to switch back to 24p", 3.0)
        return
    end
    mp.add_timeout(0.5, function()
        mp.command("quit")
    end)
end

local function toggle_rife()
    local active_fps = get_active_fps_mode()
    if active_fps == "40" then
        launch_rife(30)
    elseif active_fps == "30" then
        switch_back_to_24p()
    else
        launch_rife(40)
    end
end

local function apply_preset(idx, silent)
    local p = presets[idx]
    if not p then
        return
    end
    local valid_shaders, missing_shaders = resolve_existing_shaders(p.shaders)
    mp.set_property_native("glsl-shaders", valid_shaders)
    mp.set_property("scale", p.scale)
    mp.set_property("cscale", p.cscale)
    if p.dscale then
        mp.set_property("dscale", p.dscale)
    end
    current_idx = idx
    if not silent then
        local suffix = ""
        if #missing_shaders > 0 then
            suffix = " (shader file not installed — scaler only)"
        end
        mp.osd_message(
            "Shader [" .. idx .. "/" .. #presets .. "]: " .. p.label .. suffix,
            2.5
        )
    end
end

local function cycle_preset()
    local next_idx = (current_idx % #presets) + 1
    apply_preset(next_idx, false)
end

local fps_modes = {
    {
        id = "40",
        menu = "AI RIFE 40fps (3:1)",
        header = "40fps RIFE",
        action = function() launch_rife(40) end,
    },
    {
        id = "30",
        menu = "AI RIFE 30fps (4:1)",
        header = "30fps RIFE",
        action = function() launch_rife(30) end,
    },
    {
        id = "24",
        menu = "Native 24p (RIFE OFF)",
        header = "24p",
        action = switch_back_to_24p,
    },
}

local function format_menu_row(text, is_active)
    return (is_active and "[●] " or "[ ] ") .. text .. (is_active and " ← ACTIVE" or "")
end

local function open_menu()
    if not has_input or not input or not input.select then
        mp.osd_message("mp.input unavailable — use Shift+k / Alt+f instead", 2.5)
        return
    end

    local active_fps = get_active_fps_mode()
    local fps_header = "24p"
    local items = {}
    local actions = {}

    for i = 1, #presets do
        local p = presets[i]
        local row_label = p.menu
        if #p.shaders > 0 then
            local _, missing = resolve_existing_shaders(p.shaders)
            if #missing > 0 then
                row_label = row_label .. " (not installed)"
            end
        end
        table.insert(items, format_menu_row(row_label, i == current_idx))
    end

    for i = 1, #fps_modes do
        local m = fps_modes[i]
        local is_active = (m.id == active_fps)
        if is_active then
            fps_header = m.header
        end
        table.insert(items, format_menu_row(m.menu, is_active))
        actions[#items] = function()
            if m.id == active_fps then
                mp.osd_message("This FPS mode is already active", 1.5)
            else
                m.action()
            end
        end
    end

    local active_shader = presets[current_idx] and presets[current_idx].short or ""
    local prompt = "Now: " .. fps_header .. " | " .. active_shader

    input.select({
        prompt = prompt,
        items = items,
        default_item = current_idx,
        submit = function(id)
            if id and id >= 1 and id <= #presets then
                apply_preset(id, false)
            elseif id and actions[id] then
                actions[id]()
            end
        end,
    })
end

mp.add_key_binding(nil, "open", open_menu)
mp.add_key_binding(nil, "cycle", cycle_preset)
mp.add_key_binding(nil, "rife_toggle", toggle_rife)

mp.register_event("file-loaded", function()
    if not opts.quiet then
        mp.osd_message(
            presets[current_idx].short .. " • 24p [k: Menu | Alt+f: AI RIFE 40fps]",
            2.5
        )
    end
end)
