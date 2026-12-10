# GeoSFR

GeoSFR 将 10 m、128 维 Tessera 表征细化为对齐的 2.5 m、128 维特征栅格。模型在 160 m × 160 m 窗口内运行，依次使用 4 层粗格自注意力、1 层共享查询交叉注意力和 3 层细格局部自注意力。每层使用 8 个注意力头，在粗细网格的统一坐标系中对 Query 和 Key 应用二维 RoPE。模型在双线性插值特征上预测残差。训练、评估和制图取窗口中央 80 m × 80 m 的细格，外围提供上下文。

## 数据与环境

在 L20 的 `~/work/GeoSFR` 下启用 `GESUP`。依赖版本见 `geosfr/requirements.txt`。在 `geosfr/configs/shanghai.yaml` 中填写有访问权限的原始数据和冻结的 DINOv2 权重路径。相对路径以启动命令的目录为基准。使用 `--config PATH` 指定自定义配置，使用 `--device cuda:0` 指定设备，这两个参数均放在子命令前。

| 配置字段 | 输入 |
| --- | --- |
| `tessera` | 研究区的 128 波段 Tessera GeoTIFF，采用单位为米的投影坐标系和北向 10 m 像元 |
| `aerial` | 三波段 uint8 航空 RGB GeoTIFF。上海配置使用经纬度栅格与 `gcj02`，标准地理参考使用 `wgs84` |
| `boundary` | WGS84 经纬度 GeoJSON FeatureCollection，包含研究区多边形 |
| `dino` | DINOv2 ViT-S/14 本地权重目录，包含 `config.json` 和 `model.safetensors` |
| `land` | 上海浦东的地理配准土地覆盖分类 TIFF，有效类别编码为 1–6、8 和 9 |
| `buildings` | WGS84 经纬度楼栋轮廓 GeoJSON FeatureCollection。楼栋高度探针要求三个空间分区均有有效轮廓及米制 `height` 属性 |

上海实验依赖对应版本的 Tessera、航空影像、浦东土地覆盖图和楼栋轮廓。配置提供项目内的示例位置，复现时应填入实际获得的数据。原实验的土地覆盖产品版本未记录。DINOv2 从本地加载，首次提取可生成 GB 级缓存。

## 复现上海实验

```bash
cd ~/work/GeoSFR
conda activate GESUP
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

teacher=data/cache/shanghai_teacher
cache=data/cache/shanghai_sr25
runs=results/geosfr_shanghai_sr25

python -B -m geosfr.cli prepare-teacher --output "$teacher"
python -B -m geosfr.cli prepare --teacher-cache "$teacher" --cache "$cache"
for seed in 42 43 44; do
    python -B -m geosfr.cli train --cache "$cache" --runs "$runs" --seed "$seed"
done
python -B -m geosfr.cli evaluate --cache "$cache" --runs "$runs" --output "$runs/test"
python -B -m geosfr.cli infer --run "$runs/42" --output "$runs/features_seed42.tif"
```

- **教师缓存**记录 Tessera 网格、可用中心格、空间分区和 384 维 DINOv2 token。沿投影东向连续留出训练、验证和测试片区，以有效格数拟合 6∶2∶2。每条切线两侧各去掉一个 10 m 列。DINO 以 20 m 核心区及四周 6 m 上下文取样，使用归一化零值屏蔽跨分区或无效的影像位置。
- **训练缓存**按像元相交面积将 1 m token 聚合到 2.5 m，并对齐土地覆盖及建筑覆盖率。地图监督使用从训练区抽出的 25% 有标签空间块。训练同时使用土地覆盖分类、建筑覆盖率、粗尺度回聚一致性和 DINO 局部关系损失。按验证集 mIoU 和建筑边界 F1 的均值早停并选检查点。每个种子目录包含 `checkpoint.pt`、`training.csv` 和 `run.json`。
- **留出评估**输出 `metrics.csv`、`height_predictions.csv`、`evaluation.json` 和首个种子的 `preview.npz`。指标包括土地覆盖 mIoU、容差为一个 2.5 m 像元的建筑边界 F1、粗网格边界比、回聚误差、窗口平移余弦距离和楼栋高度 MAE。高度探针按建筑和像元的相交面积汇聚冻结特征，用训练区拟合岭回归、验证区选择正则化强度、测试区报告误差。
- **制图推理**读取 Tessera、边界及所选种子的检查点，输出 128 波段 float32 BigTIFF。边界外和 Tessera 无效格写为 NaN NoData。可选的 `--window ROW COL HEIGHT WIDTH` 以裁剪后的 10 m 网格为单位，从零开始计数。

可直接复用已有完整教师缓存和 SR25 训练缓存。SR25 缓存清单记录教师缓存的绝对路径及源文件元数据，缓存加载时需能通过该路径读取对应清单。评估旧版联合监督检查点时，将 `--runs` 指向原运行目录中的 `maps_dino/`，制图时用 `--run` 指向其中的种子目录。使用新路径保存缓存、运行和导出产物。

## 代码与验收

| 模块 | 职责 |
| --- | --- |
| `spatial.py`、`teacher.py` | 航空影像配准、空间留出、DINOv2 token 提取和面积聚合 |
| `dataset.py` | 训练缓存、地图标注和带空间掩码的窗口 |
| `model.py`、`training.py`、`checkpoint.py` | RoPE 注意力、联合监督训练及检查点加载 |
| `evaluation.py`、`metrics.py`、`inference.py` | 留出评估、楼栋高度探针和栅格导出 |

准备完整缓存后，可用 `train --smoke` 和 `evaluate --smoke` 在独立输出目录验证一轮训练和少量窗口的评估。评估会读取配置中的第一个种子。合成回归测试覆盖空间留出、教师特征聚合、RoPE 掩码、检查点兼容和 GeoTIFF 对齐。

```bash
mkdir -p tmp
testdir=$(mktemp -d "$PWD/tmp/geosfr-pytest.XXXXXX")
python -B -m pytest -q -p no:cacheprovider --basetemp="$testdir" geosfr/tests
```
