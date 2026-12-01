# 驾车视角四方向视频管线（按区块参数化）

同一套代码用于 11-SW-8D 和 11-NW-19B：区块名是唯一入口参数，弯道位置、路线、地面高程和 Cesium 场景都从该区块自身的数据推导。

```powershell
python "Tile-based models/drive_views/find_curve.py"    --tile 11-NW-19B
python "Tile-based models/drive_views/build_route.py"   --tile 11-NW-19B
python "Tile-based models/drive_views/capture_views.py" --tile 11-NW-19B
python "Tile-based models/drive_views/make_report.py"   --tile 11-NW-19B
python "Tile-based models/drive_views/make_plan.py"     --tile 11-NW-19B
python "Tile-based models/drive_views/render_depth.py"  --tile 11-NW-19B
```

## 区块相关值如何得到

| 值 | 来源 |
|---|---|
| 区块边界 | `<tile>_maps/semantic.pgw` + `semantic.png` 尺寸，不写死坐标 |
| 道路中心线 | Overpass API 按区块边界外扩 220 m 查询，缓存在 `data/<tile>/osm_roads.json` |
| 弯道候选 | `find_curve.py` 按曲率筛选并按半径排序 |
| 路线 | 从选中的弯道沿相连 OSM way 自动延伸，弯心前后各取约 85 m，并裁到区块内 |
| 路面高程 | `<tile>_pointcloud/points.ply`，按路线附近点云采样 |
| 3D 场景 | `<tile>/3dtiles` + `<tile>/vendor/Cesium` |
| 输出 | `output/<tile>/` |

`find_curve.py` 默认选排名第一的弯道；要固定到某条路，可用 `build_route.py --tile ... --way-id <OSM way id>`。11-SW-8D 当初手工选定的弯道是 way `42192752`（Wyndham Street）。

## 目录

```text
drive_views/
├─ tile.py                 区块路径、边界与数据/输出目录
├─ find_curve.py           OSM 弯道候选
├─ build_route.py          路线构建 + 点云地面高程
├─ capture_views.py        四个驾驶员视角逐帧渲染
├─ capture_views.html      共享 Cesium 页面（?tile=<区块>）
├─ make_report.py          校验、弯心帧拼图、时间线
├─ make_plan.py            路线与四方向平面图
├─ render_depth.py         四个视频的相机对齐深度图/深度视频
├─ data/<tile>/            OSM 缓存、候选、路线 JSON/NPZ
└─ output/<tile>/          original/、metadata/、depth/、contact_sheet、route_plan
```

相机参数对所有区块固定：右舵驾驶位（中心线右 0.35 m）、离路面 1.50 m、前/后 0° / 180°（俯仰 −4°）、左/右 ∓65°（俯仰 −8°）、8 m/s、60 fps、1920×1080。

## 深度视频

`render_depth.py` 读取 `output/<tile>/metadata/capture_report.json` 中的时间线和相机参数，逐帧用 Open3D（网格射线投射 / 点云投影）输出与 `original/*.mp4` 对齐的深度：

```powershell
python "Tile-based models/drive_views/render_depth.py" --tile 11-NW-19B
python "Tile-based models/drive_views/render_depth.py" --tile 11-NW-19B --views front --max-frames 120
python "Tile-based models/drive_views/render_depth.py" --tile 11-NW-19B --source pointcloud
```

默认几何是支撑标记点云的 **Individualised 稠密网格**（`Individualised models/download/<tile>_GLTF`），首次运行会合并并缓存为 `output/<tile>/depth/tile_mesh.ply`；没有该网格时自动回退到 `<tile>_pointcloud/points.ply`。`--source pointcloud` 可显式使用点云投影。网格模式默认对边缘和地面缺口做 inpaint/路面补洞；如需保留原始空洞，加 `--no-mesh-fill`。

输出：

```text
output/<tile>/depth/
├─ <view>_depth.mp4        彩色深度视频（1920×1080，60 fps）
├─ <view>_rgbd.mp4         RGB + 深度并排（1920×540，60 fps）
├─ <view>_overlay.mp4      RGB 与深度叠加
├─ frames/<view>/*.png     逐帧 16 位深度 PNG（默认渲染分辨率 960×540；0 = 无数据）
├─ camera_poses.csv        每帧相机位置、朝向和路线索引
├─ contact_sheet.jpg       四角度弯心深度拼图
├─ preview_<view>*.jpg     弯心深度预览
├─ tile_mesh.ply           合并后的区块网格缓存
└─ depth_report.json       参数、编码范围、覆盖率与文件清单
```

深度定义是相机前向 z 深度（米）。PNG 编码为 `0 = 无数据；1..65535 = encode_min + (code − 1) × scale_m`，默认 `0–300 m`，参数见 `depth_report.json`。PNG 默认保存渲染分辨率（960×540）；加 `--png-scale video` 可保存为 1920×1080。天空（视频顶部的黑色连通区域）不填深度，保留为无数据。

同一命令可复用到任何已完成 `capture_views.py` 且具有对应点云/Individualised 模型的区块。

11-SW-8D 的四个原始视频在重构后未重新渲染，SHA-256 与重构前一致。
