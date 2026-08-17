# Waveform Analyzer — 图片与示波器 CSV 分析

当前版本支持图片导入、结构化波形 ROI、三个独立 OCR 区域、通道颜色与 zero 校准、颜色曲线提取和编辑、开关过程 Marker/Threshold 分析，以及示波器 CSV 的波形显示和通道统计。

## 运行

环境固定在项目目录的 `.venv` 中，不依赖其他 Windows 用户的 Python、PATH 或全局包。首次使用：

```powershell
cd waveform_analyzer
.\setup.cmd
.\run.cmd
```

也可以在启动时直接打开任意本地图片：

```powershell
.\run.cmd "C:\path\to\waveform.png"
```

直接打开 CSV：

```powershell
.\run.cmd ".\examples\sample_scope.csv"
```

若不安装 PaddleOCR，可运行 `.\setup.cmd -Minimal`，之后直接手动填写参数。

`.cmd` 启动器不会修改系统的 PowerShell 执行策略。也可以直接使用虚拟环境中的解释器：

```powershell
.\.venv\Scripts\python.exe main.py
```

## 新用户环境与缓存

- Python：建议 Python 3.13；以 `python` 或 `py -3.13` 可执行为准
- 项目依赖：项目目录下的 `.venv`
- PaddleOCR 模型：`%USERPROFILE%\.paddlex\official_models`
- VS Code：打开本目录后会自动选用 `.venv\Scripts\python.exe`，并推荐 Python/Pylance 扩展

首次运行 OCR 会从 Paddle 官方 BOS 源下载并缓存模型。应用已禁用当前 Windows CPU 上不兼容的 MKLDNN 路径；Paddle 提示缺少 `ccache` 可以忽略，因为本项目不编译自定义算子。

## 软件界面与数据源

- **打开图片…**：进入截图分析模式。软件从亮度、连通区域、长边界和行连续性识别下方主放大网格，排除顶部概览、缩放工具条、右侧 Meas 栏和底部通道卡，再推荐三个橙色 OCR 区域；不使用某张图片的固定坐标模板。
- **打开示波器 CSV…**：解析原始采样数据，直接绘制各通道并计算最小值、最大值、峰峰值、均值和 RMS；不使用 OCR 或 ROI。
- **适应窗口**：恢复完整画面。图片和 CSV 均可滚轮缩放、左键拖动平移、双击复位。
- 左侧面板可以上下滚动；中间分隔条可左右拖动，调整控制区和画布宽度。

CSV 解析支持逗号、分号、制表符、常见中英文编码、表头前元数据、表头单位和无表头数值文件。不同示波器厂商的特殊导出格式如未能识别，需要提供一份脱敏样例用于适配。

## Probe ratio 填写逻辑

1. 打开图片后检查绿色 **波形绘图区**，它应只包含主放大波形网格，不包含顶部概览图、右侧测量栏和底部通道卡。
2. 三个 OCR 区域分别用于顶部信息、底部通道卡和右侧测量栏。用下拉框选择 OCR 1/2/3，再点击“重框所选 OCR 区域”。不需要的区域可框到无文字空白处。
3. 点击“识别全部 OCR 区域”，软件依次识别三个区域并合并结果。只有明确出现 `Probe 10X`、`Attenuation 100:1`，或通道同一行中的 ratio，才会预填。
4. OCR 候选值和未识别项都在 Scale/div、Offset 旁边填写；无需等到后续步骤。
5. 核对 Scale/div、单位、Offset 和“曲线颜色”后，仅对需要提取的通道勾选“参数确认”；未勾选通道会被忽略，不阻止应用。
6. 只有需要记录或应用探头倍率时，才填写 Probe ratio 并勾选“倍率确认”。修改倍率后只会取消倍率确认。
7. 仅当截图中的 Scale/div 尚未包含探头倍率时，勾选“应用 ratio 修正”。
8. 点击“应用已确认的 OCR / 通道参数”。修正公式为：

   `有效 Scale/div = 原始 Scale/div × Probe ratio`

注意：多数示波器截图显示的 Scale/div 已包含其内部配置的探头倍率，这种情况不要重复勾选修正。OCR 不会从 `50 Ω`、带宽、zoom 或 Scale/div 猜测 ratio。

## 时间轴校准

先框选 **Waveform ROI**，然后选择一种方式：

1. **点击相邻 div 校准**：填写并确认 Time/div，点击两条相邻的主垂直网格线。此模式将 Waveform ROI 左边界记为 `t=0`。
2. **两点时间校准**：填写两个已知时间和单位，再依次点击对应位置。尽量选择距离较远的两个点，以减小点击误差。

紫色虚线为两个校准点。校准结果显示时间比例、ROI 时间范围和估算的 px/div；Time/div 修改后，相邻 div 校准会自动失效并要求重新校准。

## 曲线提取质量

- 设置 zero 时，点击位置会自动吸附到附近同通道颜色的水平轨迹，并显示吸附置信度。
- 提取器按颜色建立连续路径，过滤同色游标、文字和竖直箭头；短尖刺使用鲁棒离群判断删除，五点 Savitzky–Golay 平滑只作用于非快速边沿区域，以保留 peak 和 ringing。
- Confidence 同时考虑原始观测覆盖率、安全插值、颜色距离、连续性、伪影比例、zero 与网格校准，不再只根据“有多少列找到颜色”评分。
- 提取结果表会分别显示 Missing、原始观测、安全插值比例、伪影列数和是否使用 zero 附近颜色校准。

框选 ROI 或点击校准点时，可按 `Esc` 或单击鼠标右键取消当前操作。取消重新校准会保留上一次有效校准，避免误操作丢失结果。

## 曲线提取与纵向校准

竖直网格线校准解决时间轴；横向网格间距和每通道 zero 决定纵向数值，不能省略。软件用网格自相关自动识别横/竖 px/div，置信度低时可手动修改“纵向 px/div”。

1. 点击“自动识别横/竖网格”，核对横线间距和置信度。
2. 对每个已确认通道，在“通道零位”中选择通道，点击“在波形图点击零位”，再点击截图中的彩色 0 值标记/水平位置。
3. 点击“提取曲线”。打开 **Extracted Waveform Plot**，检查每个通道的 **Missing** 和 **Confidence**。
4. 如果颜色提取过少或误提取，可调整通道颜色或“颜色容差”后重提。
5. 选择通道并点击“框选删除当前通道误识别点”，在源截图框住坏点；软件删除后插值。使用 **Undo/Redo** 撤销或重做。

## Stage 4 开关过程分析

1. 选择器件类型 **MOSFET/IGBT** 和事件 **Turn-on/Turn-off/Reverse recovery**。
2. 项目只输出 **IEC / Keysight** 正式结果：Si/SiC FET 按 IEC 60747-8，IGBT 按 IEC 60747-9；不再提供为了复现某台示波器而设的自定义百分比。
3. 指定 Voltage、Current 和可选的 Gate/Vgs 曲线。Gate 必须是第三个独立通道；没有 Gate 时仍可算能量和 slew rate，但 `td(on)/tr/td(off)/tf` 显示 N/A。
4. 点击 **Auto Detect Markers**；检查紫色 Start/End Marker、红色 Threshold 和 Marker 表。
5. 在 **Extracted Waveform Plot** 拖动紫色 Marker 或红色 Threshold。Threshold 拖动后会更新检测比例；点击 **Recalculate**。
6. 检查 IEC 与 Tek WBG SET 两组 Eon/Eoff、峰值和时间结果。没有原始 WFM 时，两组都由截图/CSV 估算，其中第二组明确标为“ZIP 规则参考”，不能当作原始 WFM 结果。

### “IEC 边界”是什么意思，什么时候调整

它是积分和时序的百分比 crossing，不是误差补偿旋钮。当前 IEC 档使用：

- Turn-on：`Eon = ∫Vds·Id·dt`，积分 `Id 10% → Vds 10%`；`td(on) = Vgs 10% → Vds 90%`；`tr = Vds 90% → Vds 10%`；`ton = td(on)+tr`。
- Tek WBG SET：同名 ZIP 存在时，在同一份原始 WFM 上另按 SET 的 `SLTYPE/STLTYPE` 与绝对阈值计算。Turn-on 使用 WBGEON/WBGTDON/WBGTR；Turn-off 使用 WBGEOFF/WBGTDOFF/WBGTF，不同记录的 `tf` 可以选择 Id 或 Vds。
- 开通和关断都存在 dv/dt 与 di/dt。Keysight 的正式结果是在对应 10%–90% 区间求导并报告最大值；ZIP2 threshold 平均值作为第二组对照。
- Turn-on 优先显示 `Eon [µJ]、Ipeak [A]、td(on) [ns]、tr [ns]、di/dt [kA/µs]`。
- Turn-off 优先显示 `Eoff [µJ]、Vpeak [V]、td(off) [ns]、tf [ns]、dV/dt [kV/µs]`。
- Reverse recovery 使用 Keysight 可由示波器实现的 JESD24-10 实用算法：从第一次 `I=0` crossing 到反向峰值后的 `25% Irr` crossing，优先显示 `Err [µJ]、trr [ns]、Irr [A]、Qrr [nC]、dir/dt [kA/µs]`。Keysight 明确说明其软件没有采用 IEC 60747-8 中难以由示波器确定终点的原始恢复算法。

样例 ZIP 的 `.set` 经核对确实把 Meas9 配为 `Id 67% → Id 100%`。它作为自定义对照保留，但不会替代 IEC 10%–90% 正式结果。

### Slew rate 的两组结果

- **IEC 10–90% max**：正式协议结果，在信号 10%–90% 区间内报告导数最大值。
- **ZIP2 自定义平均**：固定 `Id/Ic 67%–100%`、`Vds/Vce 50%–80%`，用两个 threshold crossing 的幅值差除以时间差。ZIP2 原始 WFM 的 VDS 结果为 `22.638 kV/µs`，对截图 Meas `22.79 kV/µs`。

Ipeak/Vpeak 不使用百分比窗口。曲线提取先通过 zero、px/div 和 Scale/div 将“零点到顶点”的像素距离换算成物理值，再用11点中值顶点检测抑制孤立噪声；真实峰顶和 overshoot 保留。

默认假设示波器及探头已完成 deskew。同名 ZIP 可读时，IEC 与 Tek SET 两套边界都在同一份原始 WFM 上计算；否则输出截图/CSV 的 IEC 与固定 Tek 百分比参考值，不把参考值标记成“原始 WFM + SET”。

### Eon 误差排查顺序

1. 先核对 Voltage/Current 的物理通道和 Scale/div。Eon 与两个量程线性相关；把 `200 V/div` 填成 `400 V/div` 会让 Eon 精确翻倍。
2. 核对横向 px/div 与 Time/div；时间比例误差会同比进入能量。
3. 核对两个通道的 zero、探头倍率是否已包含在示波器显示量程中，以及是否重复应用 ratio。
4. 检查提取图在积分区间内是否跟随真实曲线，尤其不要把游标、注释框或同色 Math 曲线当成信号。
5. 最后核对边界规则、稳定区算法和滤波；默认使用示波器已经 deskew 后的显示波形。

本项目不读取截图右侧 Meas 数值参与积分，也不按 Meas 反推 Marker；Meas 只在计算完成后作为独立对照。

参考：[Keysight 对 IEC 开关参数的说明](https://helpfiles.keysight.com/sp/PD1000A/Content/PD1500A%20DPT%20Tests/Parameter%20Extraction/TurnOnOffCharacteristics.htm)、[Keysight 反向恢复算法](https://helpfiles.keysight.com/sp/PD1000A/Content/PD1500A%20DPT%20Tests/Parameter%20Extraction/ReverseRecoveryCalculated.htm)、[Keysight deskew 校准说明](https://helpfiles.keysight.com/sp/PD1000A/Content/PD1500A%20DPT%20Tests/PD1500A/PD1500aCalibration_Full.htm)。

CSV 已自带时间和物理采样值，因此可跳过 OCR、ROI、网格和 zero 校准，载入后直接在 Stage 4 选择 Voltage/Current 通道并检测 Marker。

## 测试

```powershell
.\test.cmd
```
