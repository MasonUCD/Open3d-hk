# 11-SW-8D 驾车拐弯：驾驶员视角四方向原始视频（60 fps）

数据来自已下载的 **Tile-based models / 11-SW-8D** 区块（3D Tiles，EPSG:2326），用本地 Cesium 场景渲染。OSM 只用于定位公共道路中心线；画面中的建筑、道路、树木和纹理均来自该区块模型。

## 弯道

| 项目 | 值 |
|---|---|
| 道路 | Wyndham Street（云咸街）弯位及东向连接段 |
| 弯心 | E 834047.8, N 815692.2（EPSG:2326） |
| 弯道半径 | 约 23 m（20 m 窗口平滑曲率估计） |
| 行驶方向 | 按 OSM oneway 方向由北向南入弯，随后转向东 |
| 拍摄区间 | 弯心前后各约 67 m，共约 134.5 m |
| 车速 | 8 m/s（约 29 km/h） |
| 分辨率 / 帧率 | 1920 × 1080 / **60 fps** |
| 单条时长 | 约 16.8 s（1009 帧） |

## 四个角度

四个相机都固定在**驾驶员座位**：右舵车，位于车辆中心线右侧 0.35 m、离路面 1.50 m。它们相对车头保持固定朝向，随车一起通过弯道。

1. **`original/01_front.mp4`** — 前方（车头方向 0°，俯仰 −4°），透过挡风玻璃看道路。
2. **`original/02_rear.mp4`** — 后方（车头方向 180°，俯仰 −4°），从后窗回看刚经过的弯道。
3. **`original/03_left.mp4`** — 左侧（车头方向 −65°，俯仰 −8°），左侧车窗视角。
4. **`original/04_right.mp4`** — 右侧（车头方向 +65°，俯仰 −8°），右侧车窗视角。

左右视角没有死板地设为 90°：镜头水平视场 60°，−65°/+65° 的偏航已经覆盖到 90° 正侧方向，同时把道路和街边保留在画面里，避免画面被贴得很近的建筑外墙占满。

## 文件

```text
output/11-SW-8D/
├─ original/                 四个未剪辑原始视频（60 fps）
├─ metadata/
│  ├─ *_apex.jpg             每条视频经过弯心时的原始帧
│  ├─ timeline_sheet.jpg     每条视频 0%–100% 抽帧检查图
│  ├─ capture_report.json    相机参数与文件清单
│  └─ verification.json      帧数、时长、分辨率、SHA-256、角度差异
├─ contact_sheet.jpg         四角度弯心帧拼图
└─ route_plan.png            路线与四个拍摄朝向平面图
```

**四个原始视频保留在 `original/`，未做二次剪辑、变速或叠加字幕。** 本次没有添加任何车辆模型；四个画面都是驾驶员位置直接看到的场景。

## 复现

```powershell
python "Tile-based models/drive_views/find_curve.py"    --tile 11-SW-8D
python "Tile-based models/drive_views/build_route.py"   --tile 11-SW-8D --way-id 42192752
python "Tile-based models/drive_views/capture_views.py" --tile 11-SW-8D
python "Tile-based models/drive_views/make_report.py"   --tile 11-SW-8D
python "Tile-based models/drive_views/make_plan.py"     --tile 11-SW-8D
```

`--way-id 42192752` 固定到本视频使用的 Wyndham Street 弯位；不加时 `find_curve.py` 会在区块内自动选择排名最高的弯道。`capture_views.py` 会启动 `11-SW-8D/serve.py`，用 Playwright + Edge 打开共享页面 `Tile-based models/drive_views/capture_views.html?tile=11-SW-8D`，逐帧推进 60 fps 并写入 `output/11-SW-8D/original/`。
