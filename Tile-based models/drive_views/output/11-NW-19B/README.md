# 11-NW-19B 驾车拐弯：驾驶员视角四方向原始视频（60 fps）

数据来自已下载的 **Tile-based models / 11-NW-19B** 区块（3D Tiles，EPSG:2326），用本地 Cesium 场景渲染。OSM 只用于定位公共道路中心线；画面中的建筑、道路、行人和纹理均来自该区块模型。

本次没有为 11-NW-19B 单独写渲染代码：`find_curve.py`、`build_route.py`、`capture_views.py`、`make_report.py`、`make_plan.py` 与 11-SW-8D 完全相同，只把区块名作为参数。

## 弯道

| 项目 | 值 |
|---|---|
| 道路 | 西洋菜南街（Sai Yeung Choi Street South），由 Bute Street 右转进入 |
| 弯心 | E 835499.5, N 820345.4（EPSG:2326） |
| 弯道半径 | 弯心局部约 10 m；40 m 窗口平滑约 33 m |
| 行驶方向 | 沿 Bute Street 向东接近，在路口转入西洋菜南街向南 |
| 拍摄区间 | 弯心前约 58 m、后约 85 m，共 143 m |
| 车速 | 8 m/s（约 29 km/h） |
| 分辨率 / 帧率 | 1920 × 1080 / **60 fps** |
| 单条时长 | 13.37 s（802 帧） |

## 四个角度

四个相机都固定在**驾驶员座位**：右舵车，位于车辆中心线右侧 0.35 m、离路面 1.50 m。它们相对车头保持固定朝向，随车一起通过弯道。

1. **`original/01_front.mp4`** — 前方（车头方向 0°，俯仰 −4°），透过挡风玻璃看道路。
2. **`original/02_rear.mp4`** — 后方（车头方向 180°，俯仰 −4°），从后窗回看刚经过的弯道。
3. **`original/03_left.mp4`** — 左侧（车头方向 −65°，俯仰 −8°），左侧车窗视角。
4. **`original/04_right.mp4`** — 右侧（车头方向 +65°，俯仰 −8°），右侧车窗视角。

左右视角与 11-SW-8D 一致采用 ±65°：60° 水平视场下已覆盖 90° 正侧方向，同时保留道路和街边，避免画面被近距离建筑外墙占满。

## 文件

```text
output/11-NW-19B/
├─ original/                 四个未剪辑原始视频（60 fps）
├─ metadata/
│  ├─ *_apex.jpg             每条视频经过弯心时的原始帧
│  ├─ timeline_sheet.jpg     每条视频 0%–100% 抽帧检查图
│  ├─ capture_report.json    相机参数与文件清单
│  └─ verification.json      帧数、时长、分辨率、SHA-256、角度差异
├─ depth/                    四方向深度视频、RGB-D、叠加、16 位逐帧 PNG
├─ contact_sheet.jpg         四角度弯心帧拼图
└─ route_plan.png            路线与四个拍摄朝向平面图
```

**四个原始视频保留在 `original/`，未做二次剪辑、变速或叠加字幕。**

## 深度

`depth/` 由 `render_depth.py` 生成，相机时间线与 `original/*.mp4` 完全相同（802 帧、60 fps、驾驶员座位 1.50 m）：

| 文件 | 内容 |
|---|---|
| `depth/<view>_depth.mp4` | 彩色深度视频，1920×1080，近红远蓝 |
| `depth/<view>_rgbd.mp4` | RGB 与深度并排，1920×540 |
| `depth/<view>_overlay.mp4` | RGB 与深度叠加 |
| `depth/frames/<view>/*.png` | 逐帧 16 位深度，960×540，`0` 表示无数据 |
| `depth/camera_poses.csv` | 每帧相机位置、朝向、路线索引 |
| `depth/depth_report.json` | 深度范围、编码比例、覆盖率和参数 |

深度为相机前向 z 深度（米），PNG 使用全局 `0–300 m` 线性编码；解码方式记录在 `depth_report.json`。默认几何是标记点云背后的 **Individualised 稠密网格**（合并后缓存在 `depth/tile_mesh.ply`），因此建筑和地面是连续表面；`--source pointcloud` 可切换到点云直接投影。天空保持无深度（PNG 0），不做填充。

```powershell
python "Tile-based models/drive_views/render_depth.py" --tile 11-NW-19B
```

## 复现

```powershell
python "Tile-based models/drive_views/find_curve.py" --tile 11-NW-19B
python "Tile-based models/drive_views/build_route.py" --tile 11-NW-19B
python "Tile-based models/drive_views/capture_views.py" --tile 11-NW-19B
python "Tile-based models/drive_views/make_report.py" --tile 11-NW-19B
python "Tile-based models/drive_views/make_plan.py" --tile 11-NW-19B
python "Tile-based models/drive_views/render_depth.py" --tile 11-NW-19B
```

`capture_views.py` 会启动该区块的 `serve.py`，用 Playwright + Edge 打开共享页面 `Tile-based models/drive_views/capture_views.html?tile=11-NW-19B`，逐帧推进 60 fps 并写入 `output/11-NW-19B/original/`。
