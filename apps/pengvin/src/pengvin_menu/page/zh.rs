fn line(s: &str) -> String {
    match s {
        "Water Filter" => "水面滤波".into(),
        "Fog Smoothing" => "雾效平滑".into(),
        "Less blocky fog and smoke. Full looks best, uses more GPU time and needs an AMD card." => {
            "减少雾和烟雾的块状感。“完整”效果最好，会增加 GPU 耗时，且需要 AMD 显卡。".into()
        }
        "Requires Built-in TAAU." => "需要开启内置 TAAU。".into(),
        "Changes apply on the next launch." => "更改将在下次启动时生效。".into(),
        "Third-Person FOV on Foot" => "步行第三人称视野".into(),
        "Third-Person FOV in Vehicles" => "载具第三人称视野".into(),
        "First-Person FOV on Foot" => "步行第一人称视野".into(),
        "First-Person FOV in Vehicles" => "载具第一人称视野".into(),
        "Steam Controller HD Haptics" => "Steam 手柄高清触觉反馈".into(),
        "Camera turn speed." => "镜头转动速度。".into(),
        "Turn speed while aiming." => "瞄准时的转向速度。".into(),
        "Requires an optimized model." => "需要使用优化版模型。".into(),
        "Update DLSSNR-AMD in Graphics Components and restart." => {
            "请在图形组件中更新 DLSSNR-AMD，然后重启。".into()
        }
        "Lower is faster and stays close to the full model. Applies on the next launch." => {
            "降低质量可以提高速度，画面效果仍接近完整模型。下次启动时生效。".into()
        }
        "16-bit History" => "16 位历史缓冲".into(),
        "Achievements" => "成就".into(),
        "Advanced" => "高级".into(),
        "APPLY PRESET" => "应用预设".into(),
        "Accelerated Grading" => "加速调色".into(),
        "Adaptive Triggers" => "自适应扳机".into(),
        "Adds a generated frame between rendered frames. Disabled during benchmarks." => {
            "在渲染帧之间插入生成帧。基准测试期间禁用。".into()
        }
        "Adjusts the contrast between nearby light and dark areas." => {
            "调整相邻明暗区域之间的局部对比度。".into()
        }
        "Adjusts the definition of fine textures." => "调整精细纹理的清晰度。".into(),
        "Aim Sensitivity" => "瞄准灵敏度".into(),
        "Also controls the screen color gradient." => "同时控制屏幕色彩渐变与暗角。".into(),
        "Anti-Aliasing" => "抗锯齿".into(),
        "Applies on next launch." => "下次启动时生效。".into(),
        "Applies the selected style's color grade." => "应用所选风格的色彩分级。".into(),
        "Apply this resolution?" => "应用此分辨率吗？".into(),
        "Are you sure you want to exit the game?" => "确定要退出游戏吗？".into(),
        "Aspect Ratio" => "宽高比".into(),
        "Auto" => "自动".into(),
        "Auto uses AMD's choice for this card." => {
            "自动模式会使用 AMD 为当前显卡推荐的模型。".into()
        }
        "BENCHMARK" => "基准测试".into(),
        "Balanced" => "均衡".into(),
        "Benchmark unavailable." => "基准测试暂不可用。".into(),
        "Blurs fast movement of the camera and of objects." => {
            "为快速移动的镜头和物体添加模糊效果。".into()
        }
        "Blurs objects outside the camera's focus." => "模糊镜头焦点以外的物体。".into(),
        "Bottom Left" => "左下".into(),
        "Bottom Right" => "右下".into(),
        "Build" => "构建版本".into(),
        "Camera and HUD" => "镜头与 HUD".into(),
        "CANCEL" => "取消".into(),
        "Captures" => "性能捕获".into(),
        "CONFIRM" => "确认".into(),
        "CONTINUE" => "继续".into(),
        "Controller" => "手柄".into(),
        "Controller Buttons" => "手柄按键".into(),
        "Controls" => "操作".into(),
        "Camera turn speed. Applies on the next launch." => "镜头转动速度。下次启动时生效。".into(),
        "Can raise the frame rate when the graphics card is the limit." => {
            "在显卡成为瓶颈时可提高帧率。".into()
        }
        "Capture Performance" => "开始记录性能".into(),
        "Changes the color and contrast of the picture." => "调整画面的色彩与对比度。".into(),
        "Changes the neural rendering model on the next launch." => {
            "下次启动时切换神经渲染模型。".into()
        }
        "Choose FSR, DLSS or XeSS upscaling." => "请先选择 FSR、DLSS 或 XeSS 超分辨率。".into(),
        "Choose a playthrough to see its saves." => "选择一个周目查看其中的存档。".into(),
        "Color Filter" => "色彩滤镜".into(),
        "Console" => "主机型号".into(),
        "Controlled by the upscaler." => "由超分辨率技术控制。".into(),
        "Controls the atmospheric distortion caused by hot air." => {
            "控制热空气造成的大气扭曲效果。".into()
        }
        "Custom" => "自定义".into(),
        "Custom uses the Light Bar Brightness slider." => "“自定义”时使用下方灯条亮度滑块。".into(),
        "DELETE SAVE" => "删除存档".into(),
        "Detail" => "细节".into(),
        "DIAGNOSTICS" => "诊断".into(),
        "Discord" => "Discord".into(),
        "DISPLAY" => "显示".into(),
        "DLSS Model Preset" => "DLSS 模型预设".into(),
        "Default" => "默认".into(),
        "Delete this save?" => "确定删除此存档吗？".into(),
        "Depth of Field" => "景深".into(),
        "Detect Skin" => "皮肤检测".into(),
        "Dims or turns off the DualSense and DualShock 4 light bar and player LEDs." => {
            "调暗或关闭 DualSense / DualShock 4 的灯条和玩家指示灯。".into()
        }
        "Disabled" => "禁用".into(),
        "DualSense Speaker" => "DualSense 扬声器".into(),
        "DualSense trigger resistance and vibration." => "调整 DualSense 扳机阻力和振动。".into(),
        "Effects" => "效果".into(),
        "EXIT GAME" => "退出游戏".into(),
        "Enabled" => "启用".into(),
        "Exit Game" => "退出游戏".into(),
        "FRAME GENERATION" => "帧生成".into(),
        "FSR 4 Model" => "FSR 4 模型".into(),
        "FSR 4 needs RDNA 2+. Install DLSS or XeSS in Graphics Components." => {
            "FSR 4 需要 RDNA 2 或更新架构。可在图形组件中安装 DLSS 或 XeSS。".into()
        }
        "FSR Sharpness" => "FSR 锐化".into(),
        "FSR files missing. Install them in Graphics Components." => {
            "缺少 FSR 文件，请在图形组件中安装。".into()
        }
        "Fewer" => "较少".into(),
        "Fewer and Fewest leave out more small objects." => {
            "选择“较少”或“最少”会隐藏更多小物体。".into()
        }
        "Fewest" => "最少".into(),
        "Finish Capture" => "结束记录".into(),
        "Finish Recording" => "结束录制".into(),
        "Fixed Noise Pattern" => "固定噪点模式".into(),
        "Follow the title or choose a fixed light bar color." => {
            "跟随游戏状态或指定固定灯条颜色。".into()
        }
        "Frame Generation" => "帧生成".into(),
        "Frame Rate Limit" => "帧率上限".into(),
        "Frame Blending" => "生成帧混合".into(),
        "Full" => "完整".into(),
        "Fullscreen" => "全屏".into(),
        "Fullscreen or windowed." => "选择全屏或窗口模式。".into(),
        "GAME" => "游戏".into(),
        "GENERAL" => "常规".into(),
        "GPU Wait can reduce input lag at the cost of frame rate." => {
            "GPU 等待可降低输入延迟，但可能略微影响帧率。".into()
        }
        "GRAPHICS" => "画质".into(),
        "Gamma" => "伽马值".into(),
        "Graphics Device" => "显卡".into(),
        "Grass Detail Distance" => "草地细节距离".into(),
        "Hardware" => "硬件".into(),
        "HDR Output" => "HDR 输出".into(),
        "HDR10 output. Applies on the next launch." => "输出 HDR10 画面。下次启动时生效。".into(),
        "HUD and Minimap Size" => "HUD 与小地图大小".into(),
        "Heat Haze" => "热浪扭曲".into(),
        "High" => "高".into(),
        "Higher is crisper. Too high adds halos." => "越高越锐利，过高会产生光晕伪影。".into(),
        "Higher values keep distant trees detailed for longer." => {
            "数值越高，远处的树木保持高细节的距离越远。".into()
        }
        "Higher values make the effect stronger." => "数值越高效果越强。".into(),
        "Higher values reduce flicker but can leave trails in motion." => {
            "数值越高闪烁越少，但高速运动时可能产生轻微拖影。".into()
        }
        "How far away grass is drawn in detail." => "设置草地保持精细显示的距离。".into(),
        "How far buildings and objects keep their detailed models. Lower values improve performance and use less video memory." => {
            "设置建筑和物体保留精细模型的距离。降低此值能提高帧率并节省显存。".into()
        }
        "How much fast movement blurs." => "调整快速移动时的模糊程度。".into(),
        "How strongly a wired DualSense's haptics play." => {
            "有线连接 DualSense 时的触觉反馈强度。".into()
        }
        "INPUT" => "输入".into(),
        "If you restart now, you will lose all progress since your last save." => {
            "立即重启会丢失上次保存后的所有进度。".into()
        }
        "Input History" => "输入历史".into(),
        "Install DLSSNR-AMD in Graphics Components and restart." => {
            "请在图形组件中安装 DLSSNR-AMD，然后重启。".into()
        }
        "Intensity" => "强度".into(),
        "Keeps skin detail at the same strength as other textures." => {
            "保持皮肤细节与其他纹理相同的强度。".into()
        }
        "Keeps the grain pattern steady across frames." => "使胶片噪点在帧间保持稳定。".into(),
        "LOAD SAVE" => "读取存档".into(),
        "Late-Frame Catch-Up" => "迟到帧追赶".into(),
        "Launch options override saved settings." => "启动参数优先于已保存的设置。".into(),
        "Lets you adjust skin detail separately." => "允许单独调节皮肤细节。".into(),
        "Level of Detail" => "细节层次 (LOD)".into(),
        "Light Bar Brightness" => "灯条亮度".into(),
        "Light Bar Color" => "灯条颜色".into(),
        "Light Bar Level" => "灯条模式".into(),
        "Light bouncing off nearby surfaces." => "模拟周围表面反弹的光线。".into(),
        "Lite" => "精简".into(),
        "Lite needs less GPU time than Full." => "精简版比完整版占用更少的 GPU 时间。".into(),
        "Load this save? Progress since your last save is lost." => {
            "读取此存档吗？上次保存后的进度将会丢失。".into()
        }
        "Local Detail" => "局部细节".into(),
        "Local Tone" => "局部色调".into(),
        "Low" => "低".into(),
        "Low Latency" => "低延迟模式".into(),
        "Lower is faster but blurrier." => "越低越流畅，但画面越模糊。".into(),
        "Lower settings use less video memory." => "降低此设置可减少显存占用。".into(),
        "Lower values show more of the map. The default is 5." => {
            "数值越小显示地图范围越大，默认为 5。".into()
        }
        "Lower values soften skin textures." => "数值越低皮肤纹理越柔和。".into(),
        "M/L: sharpest, slowest. K: balanced. J: less ghosting, more flicker. E/F: fastest, softest." => {
            "M/L 最锐利但较慢；K 均衡；J 残影更少但闪烁略多；E/F 最快最柔和。".into()
        }
        "MANGOHUD" => "MangoHud".into(),
        "MEMORY" => "内存".into(),
        "MODS" => "模组".into(),
        "Mouse" => "鼠标".into(),
        "Makes a new, empty playthrough." => "创建一个没有存档的新周目。".into(),
        "Mark This Moment" => "标记当前时刻".into(),
        "Match Local Detail" => "匹配局部细节".into(),
        "Medium" => "中".into(),
        "Midtone brightness. 15 is the middle." => "中间调亮度，15 为居中值。".into(),
        "Mini" => "迷你".into(),
        "Mini has no background." => "迷你模式没有背景。".into(),
        "Minimal" => "最低".into(),
        "Minimal turns off most ray-traced effects and can make rooms very dark." => {
            "“最低”会关闭大部分光线追踪效果，可能使室内非常暗。".into()
        }
        "Minimap Zoom" => "小地图缩放".into(),
        "Model" => "模型".into(),
        "Mods can register settings and hotkeys when the title starts." => {
            "模组可以在游戏启动时注册设置和快捷键。".into()
        }
        "Moment Marked" => "已标记当前时刻".into(),
        "More detail at each step. F3 cycles." => {
            "逐级增加显示信息量，游戏中按 F3 循环切换。".into()
        }
        "Motion Blur" => "动态模糊".into(),
        "Motion Blur Strength" => "动态模糊强度".into(),
        "Mouse Sensitivity" => "鼠标灵敏度".into(),
        "Move past 240 to uncap gameplay." => "将滑块调到 240 以上即可解除游戏帧率限制。".into(),
        "Multiplier" => "帧生成倍率".into(),
        "Mute" => "静音".into(),
        "Neural Rendering" => "神经渲染".into(),
        "NEXT LAUNCH" => "下次启动".into(),
        "No" => "否".into(),
        "Native" => "原生".into(),
        "New Playthrough" => "新建周目".into(),
        "No saves yet" => "暂无存档".into(),
        "No mod settings or hotkeys registered." => "暂无模组设置或快捷键。".into(),
        "Not applied with frame generation." => "开启帧生成时不生效。".into(),
        "OVERLAYS" => "叠加层".into(),
        "Off" => "关".into(),
        "Off uses WASD and the left stick in mods' apps." => {
            "关闭时，在模组的应用中使用 WASD 和左摇杆。".into()
        }
        "On" => "开".into(),
        "Output Resolution" => "输出分辨率".into(),
        "Overlay Background Opacity" => "叠加层背景不透明度".into(),
        "Overlay Corner" => "叠加层位置".into(),
        "Overlay Opacity" => "叠加层不透明度".into(),
        "Overlay Size" => "叠加层大小".into(),
        "Overridden by Render Scale." => "已由渲染比例覆盖。".into(),
        "Paths" => "路径".into(),
        "PENGVIN" => "PengVIn".into(),
        "PERFORMANCE OVERLAY" => "性能监控".into(),
        "Picture" => "画面".into(),
        "PLAYTHROUGH" => "游戏周目".into(),
        "PengVIn Version" => "PengVIn 版本".into(),
        "Performance" => "性能".into(),
        "Performance Overlay" => "性能监控面板".into(),
        "Plays a fixed scene and records performance." => "播放固定场景并记录性能数据。".into(),
        "Playthrough" => "游戏周目".into(),
        "Quality" => "质量".into(),
        "RAY TRACING" => "光线追踪".into(),
        "REPORT A PROBLEM" => "报告问题".into(),
        "RESOLUTION" => "分辨率".into(),
        "RESTART NOW" => "立即重启".into(),
        "RESTART REQUIRED" => "需要重启".into(),
        "Ray Tracing" => "光线追踪".into(),
        "Ray-Traced Lighting" => "光追光照".into(),
        "Ray-Traced Reflections" => "光追反射".into(),
        "Ray-Traced Shadows" => "光追阴影".into(),
        "Ray-traced shadows from the sun and lights." => {
            "使用光线追踪计算阳光和灯光产生的阴影。".into()
        }
        "Record Controls" => "录制按键操作".into(),
        "Records menu events in pengvin-menu.log." => "将菜单事件记录到 pengvin-menu.log。".into(),
        "Records up to 30 seconds. Shift+F3 starts or stops a capture during play." => {
            "最多记录 30 秒。游戏中按 Shift+F3 开始或结束记录。".into()
        }
        "Records what your buttons do in the title for up to 60 seconds, never what you type." => {
            "最多录制 60 秒的游戏按键操作，不会记录你输入的文字。".into()
        }
        "Reduces shimmering along edges." => "减少画面边缘的闪烁。".into(),
        "Reduces the cost of color grading." => "降低色彩分级的性能开销。".into(),
        "Refines fine detail at the cost of GPU time." => {
            "以额外 GPU 耗时换取更精细的细节表现。".into()
        }
        "Reflections in glass, water and shiny surfaces." => "玻璃、水面和光滑表面的反射。".into(),
        "Refresh-Slot Pacing" => "刷新槽位帧节奏".into(),
        "Removes the warm yellow-green tint." => "移除画面偏黄绿的暖色调滤镜。".into(),
        "Rename Playthrough" => "重命名周目".into(),
        "Renames this playthrough." => "修改当前周目的名称。".into(),
        "Replace all graphics settings? Distance and motion blur change when you close this menu. The rest apply on next launch." => {
            "要替换所有画质设置吗？距离和动态模糊会在关闭菜单后生效，其余设置将在下次启动时生效。"
                .into()
        }
        "Requires AMD FSR 4." => "需要开启 AMD FSR 4。".into(),
        "Requires AMD FSR." => "需要开启 AMD FSR。".into(),
        "Requires Frame Generation." => "需要开启帧生成。".into(),
        "Requires Intel XeFG." => "需要开启 Intel XeFG。".into(),
        "Requires Motion Blur." => "需要开启动态模糊。".into(),
        "Requires NVIDIA DLSS." => "需要开启 NVIDIA DLSS。".into(),
        "Requires Ray Tracing set to Custom." => "请将光线追踪设为“自定义”。".into(),
        "Requires an AMD Radeon RX 9000 card on RADV." => {
            "需要 AMD Radeon RX 9000 系列显卡与 RADV 驱动。".into()
        }
        "Requires the performance overlay." => "需要开启性能监控。".into(),
        "Requires upscaling." => "需要先开启超分辨率。".into(),
        "Resizes the HUD and minimap." => "调整 HUD 与小地图的显示比例。".into(),
        "Route controller audio to the DualSense speaker (wired only). Off sends it to the main audio output." => {
            "将手柄音频发送至 DualSense 扬声器（仅限有线连接）。关闭时使用主音频输出。".into()
        }
        "Rumble Strength" => "震动强度".into(),
        "Run Benchmark" => "运行基准测试".into(),
        "SAVES" => "存档".into(),
        "Shaders" => "着色器".into(),
        "START PLAYTHROUGH" => "开始周目".into(),
        "Save Diagnostics" => "保存诊断信息".into(),
        "Save Game" => "保存游戏".into(),
        "Save changes that require a restart?" => "保存需要重启才能生效的更改吗？".into(),
        "Saves this moment for a problem report you review after playing." => {
            "记录此刻的游戏状态，退出游戏后可在问题报告中查看。".into()
        }
        "Saves your current progress to a new slot. A save made during a mission loads from its start." => {
            "将当前进度保存到新存档位。读取任务中保存的存档时，会从任务开头开始。".into()
        }
        "Set by a launch option." => "由启动参数指定。".into(),
        "Set to 0 to release the DualSense triggers." => {
            "设为 0 释放 DualSense 自适应扳机阻力。".into()
        }
        "Set to 0 to turn off rumble." => "设为 0 关闭震动。".into(),
        "Show Advanced" => "显示高级选项".into(),
        "Shown frames per rendered frame. FSR: 2x only." => {
            "每个渲染帧对应的显示帧数。FSR 仅支持 2 倍。".into()
        }
        "Shows all graphics settings, grouped by category." => {
            "按分类显示全部高级画质设置。".into()
        }
        "Shows late generated frames sooner, which can make motion less even." => {
            "更早显示迟到的生成帧，可能让画面运动不够平滑。".into()
        }
        "Size of the final picture." => "设置最终输出的画面尺寸。".into(),
        "Skin Detail" => "皮肤细节".into(),
        "Skip Intro" => "跳过片头".into(),
        "Skip Videos" => "跳过视频".into(),
        "Small Objects" => "小物体细节".into(),
        "Spaces generated frames across display refreshes." => {
            "按显示器刷新周期均匀分布生成帧。".into()
        }
        "Speakers" => "扬声器".into(),
        "Start Playthrough" => "开始周目".into(),
        "Start the story from the beginning? Progress since your last save is lost." => {
            "从头开始剧情吗？上次保存后的进度将会丢失。".into()
        }
        "Starts the story from the beginning in this playthrough." => {
            "在此周目中从头开始剧情。".into()
        }
        "Stops tearing. Adds some input lag." => "消除画面撕裂，但会略微增加输入延迟。".into(),
        "Style" => "风格".into(),
        "Style Grading" => "风格调色".into(),
        "Title" => "游戏本体".into(),
        "Texture Detail" => "纹理细节".into(),
        "The panel behind the figures. Not applied with frame generation." => {
            "性能数据背板的不透明度。开启帧生成后无效。".into()
        }
        "This provider adds one frame per rendered frame." => {
            "每渲染一帧，该方案会额外生成一帧。".into()
        }
        "This resolution takes effect on the next launch. Save it?" => {
            "此分辨率将在下次启动时生效。保存设置吗？".into()
        }
        "Top Left" => "左上".into(),
        "Top Right" => "右上".into(),
        "Tree Detail Distance" => "树木细节距离".into(),
        "Trigger Strength" => "扳机阻力强度".into(),
        "Turn speed while aiming. Applies on the next launch." => {
            "瞄准时的转向速度。下次启动时生效。".into()
        }
        "UPSCALING" => "超分辨率".into(),
        "USB Haptics Strength" => "USB 触觉反馈强度".into(),
        "Ultra" => "极高".into(),
        "Ultra Performance" => "极致性能".into(),
        "Upscaler" => "超分辨率技术".into(),
        "Upscaler Quality" => "超分辨率画质".into(),
        "Use Start Playthrough to begin its story here." => "选择“开始周目”从头体验剧情。".into(),
        "Uses less video memory for previous frames." => "为历史帧使用更少的显存。".into(),
        "Uses previous frames to stabilise detail." => "利用历史帧稳定画面细节。".into(),
        "VSync" => "垂直同步 (VSync)".into(),
        "Verbose Event Logging" => "详细事件日志".into(),
        "Very High" => "很高".into(),
        "Vignette" => "暗角效果".into(),
        "Window" => "窗口".into(),
        "Walk and Drive in Phone Apps" => "在手机应用中行走和驾驶".into(),
        "Where the overlay sits." => "性能监控面板在屏幕中的位置。".into(),
        "Which output resolutions are listed." => "决定可供选择的输出分辨率列表。".into(),
        "Window Mode" => "窗口模式".into(),
        "Windowed" => "窗口".into(),
        "Writes system and settings details to pengvin-menu.log." => {
            "将系统信息和设置写入 pengvin-menu.log。".into()
        }
        "XeFG Async Compute" => "XeFG 异步计算".into(),
        "YES" => "是".into(),
        _ => {
            if let Some(key) = s
                .strip_prefix("Saves this moment for a problem report you review after playing. ")
                .and_then(|s| s.strip_suffix(" marks during play."))
            {
                return format!(
                    "记录此刻的游戏状态，退出游戏后可在问题报告中查看。游戏中按 {key} 即可标记。"
                );
            }
            if let Some(value) = s
                .strip_prefix("Current: ")
                .and_then(|v| v.strip_suffix(". Moving the slider replaces this setting."))
            {
                return format!("当前设置为{}。移动滑块会替换此设置。", fallback(value));
            }
            if let Some(value) = s
                .strip_prefix("Launch options override saved settings (")
                .and_then(|v| v.strip_suffix(")."))
            {
                return format!("启动参数优先于已保存的设置（{}）。", fallback(value));
            }
            for (prefix, zh) in [
                ("Restart required. Current: ", "需要重启。当前设置为"),
                ("Current: ", "当前设置为"),
            ] {
                if let Some(value) = s.strip_prefix(prefix).and_then(|v| v.strip_suffix('.')) {
                    return format!("{zh}{}。", fallback(value));
                }
            }
            if let Some(name) = s.strip_prefix("Requires ").and_then(|v| v.strip_suffix('.')) {
                if let Some(name) = name.strip_suffix(" set to Custom") {
                    return format!("请将{}设为“自定义”。", line(name));
                }
                let zh = line(name);
                if zh != name {
                    return format!("需要开启{zh}。");
                }
            }
            if let Some(preset) = s
                .strip_prefix("* From the ")
                .and_then(|v| v.strip_suffix(" preset."))
            {
                return format!("* 来自“{}”预设。", fallback(preset));
            }
            if let Some(rest) = s.strip_prefix("How wide the ") {
                for (en_view, zh_view) in [
                    ("third-person view on foot", "步行第三人称视野"),
                    ("third-person view in vehicles", "载具第三人称视野"),
                    ("first-person view on foot", "步行第一人称视野"),
                    ("first-person view in vehicles", "载具第一人称视野"),
                ] {
                    if let Some(after) = rest.strip_prefix(en_view) {
                        if after == " is, with aiming zoomed from it." {
                            return format!("{zh_view}的广度，瞄准时会在此基础上缩放。");
                        }
                        if let Some(deg) = after
                            .strip_prefix(
                                " is, with aiming zoomed from it; the title's own is about ",
                            )
                            .and_then(|v| v.strip_suffix('.'))
                        {
                            return format!(
                                "{zh_view}的广度，瞄准时会在此基础上缩放；游戏默认约为 {deg}。"
                            );
                        }
                    }
                }
            }
            fallback(s)
        }
    }
}

fn fallback(s: &str) -> String {
    #[cfg(feature = "launcher")]
    {
        pengvin_gui::locale::lookup("zh_CN", s)
    }
    #[cfg(not(feature = "launcher"))]
    {
        s.to_owned()
    }
}

pub(super) fn translate(s: &str) -> String {
    if !pengvin_core::hud::menu_zh_cn() {
        return s.to_owned();
    }
    s.split('\n')
        .map(|part| {
            if let Some(rest) = part.strip_prefix("[i] ") {
                format!("[i] {}", line(rest))
            } else {
                line(part)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(super) fn label(raw: &'static [u8]) -> &'static [u8] {
    if !pengvin_core::hud::menu_zh_cn() {
        return raw;
    }
    let Ok(s) = std::str::from_utf8(raw.strip_suffix(b"\0").unwrap_or(raw)) else {
        return raw;
    };
    let zh = translate(s);
    if zh == s { raw } else { super::intern(&zh) }
}
