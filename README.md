接下来就交给段皓文这位大佬了



# 明眸·青光眼筛查智能体

面向基层眼底筛查的大模型智能体。医生上传一张眼底彩照，用一句话说明患者情况，智能体（DeepSeek，OpenAI 兼容接口的工具调用）会自己调用本地工具完成整个流程：

1. **视盘 / 视杯分割**：本地 PSTF-Net（极坐标 + Mamba 结构）推理，CPU 即可运行；
2. **形态学指标**：垂直 / 水平 / 面积杯盘比（vCDR / hCDR / aCDR）和 ISNT 盘沿规则；
3. **风险分层**：结合年龄、眼压、家族史，按透明的规则计分；
4. **阶梯诊疗方案**：依据中国青光眼指南（2020）、AAO PPP 等文献给出辅助建议。未确诊时不给方案，缺关键信息时会主动追问；
5. **图文筛查报告**：由智能体起草，医生复核签发后才生效。

![智能体一句话完成分析](docs/screenshot_analysis.jpg)

## 特色

- **人机互校**：医生点击的视盘中心与 AI 定位（VM-UNet）互相校验，误点到黄斑会提示并自动纠正。
- **数值溯源**：回答里的数字都能悬停查看出处，与计算结果不一致时会自动修正。
- **隐私**：眼底影像只在本机处理，发给大模型的只有数值指标和对话文字。
- **可离线**：不配 API Key 也能用。分割、指标、风险分层、诊疗方案和报告照常可用，对话改为固定模板。

| 误点黄斑自动纠正 | 诊疗方案与医生签发 |
|---|---|
| ![](docs/screenshot_click_correction.jpg) | ![](docs/screenshot_treatment_report.jpg) |

## 下载即用（Windows）

到 [Releases](../../releases) 下载 `Mingmou-Glaucoma-win64.zip`（约 285 MB），**完整解压**后双击
`明眸青光眼筛查智能体.exe`。浏览器会自动打开 <http://127.0.0.1:5010>。

- 适用于 Windows 10 / 11 64 位，不需要显卡，也不用装 Python（包里自带精简版 Python 和模型权重）。
- exe 只是一个启动器（C# 源码在 [`launcher/MingmouLauncher.cs`](launcher/MingmouLauncher.cs)），作用和 `启动.bat` 一样。如果被杀毒软件拦截，可以改用 `启动.bat`。
- **大模型对话需要你自己的 DeepSeek API Key**：点界面右上角「⚙ 大模型设置」粘贴保存即可。Key 只保存在本机的 `config/llm.local.json` 里，不会上传。

## 从源码运行

```bash
pip install -r requirements.txt        # 开发环境：Python 3.8.9 + torch 2.1.2 (CPU)
# 把 Release 包里 models/ 下的两个权重放到本仓库 models/：
#   models/pstf_w4_refuge.pth   (PSTF-Net 分割)
#   models/locator_vmunet.pth   (VM-UNet 视盘定位)
cp config/llm.local.json.example config/llm.local.json   # 可选：填入 DeepSeek API Key
python app/server.py                   # 打开 http://127.0.0.1:5010
```

自己打 Release 包：`python tools/build_release.py <portable Python 目录> <输出目录>`（打包后会扫描整个包，确认里面没有 API Key）。

## 结果（REFUGE 独立测试集 Test400，训练和选模型都没用到）

| 中心来源 | disc Dice | cup Dice | 平均 Dice | vCDR MAE | 筛查 AUC（vCDR） |
|---|---|---|---|---|---|
| 全自动（不点击） | 0.875 | 0.758 | 0.816 | 0.084 | 0.875 |
| 医生点击（模拟偏差约 26 px） | 0.888 | 0.775 | 0.831 | 0.082 | 0.875 |
| 参照：专家标注 vCDR | — | — | — | 0 | 0.946 |

筛查 AUC 低于专家标注 vCDR，主要差在视杯分割误差。所以本系统定位为**筛查辅助**，不宣称达到专家水平。

## 目录

```
app/            Flask 服务、智能体（agent/）、分割与指标引擎（engine/）、PSTF-Net 网络（pstf/）、报告（report/）、前端（static/）
config/         大模型配置；llm.local.json（含 Key）已被 .gitignore 忽略
launcher/       启动器 exe 的 C# 源码、图标、Release 包使用说明
samples/        两张示例眼底图
tools/          Release 打包脚本
```

## 声明

本项目用于科研与教学演示，结果仅供参考，不能替代眼科医生的诊断。示例图像与训练数据来自 REFUGE 挑战赛数据集，使用时请遵守其数据使用条款。
