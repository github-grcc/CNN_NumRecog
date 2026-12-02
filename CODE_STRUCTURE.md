# 代码结构说明

本文档按当前源码整理，帮助快速理解项目的文件划分、函数职责和运行逻辑。当前主源码共包含 125 个函数/方法（含类方法和嵌套函数）。

- 主源码目录：`main.py`、`src/`
- `submission/CNN_NumRecog/` 是同一份代码的提交副本，不重复展开
- `data/`、`artifacts/` 是数据与运行产物，不包含 Python 函数
- 文中行号对应当前主源码

## 1. 文件树

```text
CNN_NumRecog/
├── main.py                     命令行入口与批量实验调度
├── src/
│   ├── __init__.py             源码包说明
│   ├── data.py                 MNIST 读取、预处理和 DataLoader
│   ├── models.py               CNN 与 MLP 网络
│   ├── train.py                设备、训练、资源计量和权重保存
│   ├── evaluate.py             测试评估、可视化和单图预测
│   ├── report.py               多种子汇总与报告输出
│   ├── gui.py                  Tkinter 单图预测与实验对比界面
│   └── utils.py                运行目录、JSON、环境和包版本工具
├── examples/
│   ├── digits/                 GUI 清晰示例 0-9
│   └── ambiguous/              GUI 模糊示例
├── data/MNIST/raw/             MNIST 原始数据
├── artifacts/                  训练权重、指标、图表和汇总
├── requirements.txt            运行依赖
├── README.md                   项目概览
├── USAGE.md                    完整使用说明
├── environment.md              环境与工程结构
├── workflow.md                 网络结构
├── experiment.md               实验设置
└── submission/CNN_NumRecog/    面向提交的源码副本
```

## 2. 模块职责

```text
main.py
├── 参数解析
├── 单组训练 / 评估 / 预测
├── batch 批量实验调度
├── report 汇总
└── gui 启动 GUI

src/data.py
├── 训练/测试数据变换
├── DataLoader 构建
└── 每轮增强随机种子同步

src/models.py
├── CNN
├── MLP
└── 参数统计

src/train.py
├── 设备选择与 CUDA 自检
├── 单轮训练和评估
├── 资源计量
├── 权重保存
└── fit 完整训练流程

src/evaluate.py
├── 加载每轮权重
├── 测试曲线
├── 卷积核 / 特征图
├── 错分样本
└── 单图预处理、预测和绘图

src/report.py
├── 收集 history.json
├── 阶段/模型均值与标准差
├── CNN−MLP、增强−基础差值
└── CSV / Markdown / JSON

src/gui.py
├── 单图预测页
├── 示例集切换
├── 实验对比表
└── 曲线/卷积核/特征图/错分样本预览

src/utils.py
├── 时间戳与运行目录
├── JSON 读写
├── 环境信息
└── 包版本清单
```

## 3. 所有类与函数

### 3.1 `main.py`

```text
main.py
├── build_parser() -> ArgumentParser                         L34   构建六个子命令的参数解析器
├── run_train(args) -> None                                  L286  单组训练入口
├── run_evaluate(args) -> None                               L412  生成运行目录的评估图表
├── run_predict(args) -> None                                L431  单图预测入口
├── class CudaOutOfMemoryError(RuntimeError)                  L467  批量训练中的 CUDA OOM 标记异常
├── _is_cuda_oom(output) -> bool                             L471  判断子进程输出是否包含 CUDA OOM
├── _run_command_streaming(command) -> (int, str)            L482  执行子进程、实时转发并收集输出
├── _run_matrix(...) -> list[dict]                           L511  按阶段/模型/种子串行运行实验矩阵
├── _evaluate_runs(run_root, ...) -> list[Path]              L599  对每个运行目录执行 evaluate
├── run_batch(args) -> None                                  L654  批量实验、OOM 回退、自动评估和汇总
│   └── try_attempt(device_name, batch_size, label) -> Path  L691  一次完整矩阵尝试
├── run_gui(args) -> None                                    L846  启动 Tkinter GUI
├── run_report(args) -> None                                 L862  对已有运行目录生成汇总
└── main() -> None                                           L882  解析参数并分发子命令
```

### 3.2 `src/__init__.py`

源码包说明文件，不定义函数。

```text
src/__init__.py
└── 模块职责说明
```

### 3.3 `src/data.py`

```text
src/data.py
├── _normalize_stage(stage) -> Stage                          L40   规范化 basic/augmented
├── build_transforms(stage, train) -> v2.Compose             L62   构建图像变换流水线
├── build_dataset(stage, train, root, download) -> MNIST     L109  创建 MNIST 数据集
├── build_loader(..., batch_size=128, num_workers=0)        L138  创建 DataLoader
├── set_epoch_seed(seed, epoch) -> int                       L202  设置每轮增强随机种子
└── _smoke_test() -> None                                    L233  数据形状和增强同步自检
```

### 3.4 `src/models.py`

```text
src/models.py
├── class CNN(nn.Module)                                     L34
│   ├── __init__(num_classes=10) -> None                     L52   构建双卷积 CNN
│   └── forward(x) -> Tensor                                 L107  前向输出 logits
├── class MLP(nn.Module)                                     L123
│   ├── __init__(num_classes=10) -> None                     L137  构建全连接对照网络
│   └── forward(x) -> Tensor                                 L156  前向输出 logits
├── build_model(name) -> nn.Module                           L168  按 cnn/mlp 创建模型
├── count_parameters(model, trainable_only=True) -> int      L188  统计参数量
└── _smoke_test() -> None                                    L205  输出形状和参数量自检
```

### 3.5 `src/train.py`

```text
src/train.py
├── configure_determinism() -> None                          L30   关闭非确定性加速选项
├── set_global_seed(seed) -> None                            L48   设置 Python/PyTorch 随机种子
├── cuda_self_test(timeout_seconds=120) -> (bool, str)       L93   独立进程 CUDA 前向/反向自检
├── resolve_device(mode) -> (torch.device, str)              L126  选择 auto/cuda/cpu
├── class ResourceMonitor                                    L170
│   ├── __init__(device, interval_seconds=0.1)               L181  初始化资源采样
│   ├── _process_cpu_seconds() -> float                      L196  读取进程 CPU 时间
│   ├── _sample_loop() -> None                               L201  后台线程采样 RSS
│   ├── start() -> None                                      L214  开始计量
│   ├── stop() -> None                                       L236  结束计量并读取峰值
│   └── summary() -> dict                                    L251  返回资源指标
├── _move_batch_to_device(images, labels, device)            L285  移动 batch 到设备
├── train_one_epoch(model, loader, optimizer, criterion, ...) L302 训练一轮
├── evaluate_loss_acc(model, loader, criterion, ...)         L368  计算损失和准确率
├── save_checkpoint(path, model, epoch, config, metrics)     L418  保存权重和元数据
├── fit(model, train_loader, *, test_loader, ...)            L454  完整训练与测试流程
└── _smoke_test() -> None                                    L622  随机张量训练自检
```

### 3.6 `src/evaluate.py`

```text
src/evaluate.py
├── load_model_from_checkpoint(path, device, model_name)     L33   从 final.pt/epoch 权重恢复模型
├── evaluate_checkpoints(run_dir, test_loader, device, ...)  L79   评估所有 epoch 权重
├── plot_learning_curves(history, test_metrics, output)      L143  绘制训练/测试损失和准确率
├── plot_conv_kernels(model, output, max_kernels=16)         L220  绘制第一层卷积核
├── plot_feature_maps(model, image, output, max_channels)    L285  绘制两个卷积块特征图
│   └── capture(module, inputs, output) -> None              L323  前向 hook 捕获卷积输出
├── plot_misclassified(model, test_loader, device, ...)      L374  绘制错分样本
├── preprocess_single_image(path, invert='auto') -> Tensor   L484  图片灰度、反色、缩放和标准化
├── predict_single_image(model, image, device) -> (int, Tensor) L537 单图推理
├── plot_prediction(image, probabilities, predicted, ...)    L564  绘制输入图和概率柱状图
└── evaluate_run(run_dir, device, max_batches) -> dict       L608  一次生成全部评估图和指标
```

### 3.7 `src/report.py`

```text
src/report.py
├── collect_runs(root) -> list[dict]                         L22   递归读取 history.json
├── _mean_std(values) -> (mean, std)                          L80   均值与样本标准差
├── _format_value(value, ..., digits, scale, suffix)          L96   单数值格式化
├── _format_mean_std(mean, std, ..., digits, scale, suffix)   L108  mean ± std 格式化
├── _group_summary(runs) -> list[dict]                       L126  按阶段/模型汇总
├── _cnn_mlp_deltas(runs) -> (rows, summary)                  L164  CNN − MLP 差值
├── _augmentation_deltas(runs) -> (rows, summary)             L216  增强 − 基础差值
├── build_summary(runs) -> dict                               L293  构建完整汇总结构
├── write_summary_csv(runs, path) -> None                     L314  输出 summary.csv
├── write_summary_markdown(summary, path) -> None             L343  输出 summary.md
└── summarize_runs(root, output_dir) -> dict                  L514  收集、汇总并写出三种格式
```

### 3.8 `src/gui.py`

```text
src/gui.py
├── _choose_font(root) -> str                                 L48   选择中文字体
├── _find_summary_files(root) -> list[Path]                   L64   查找 summary.json
├── _discover_runs(root) -> list[dict]                        L81   从 history.json 发现运行
├── _discover_examples(batch_root, artifacts_root) -> list    L134  查找清晰示例
├── _discover_example_sets(...) -> dict                       L183  查找清晰/模糊示例集
├── _format_pair(mean, std, ...) -> str                       L221  格式化 mean ± std
├── _format_signed(mean, std) -> str                          L238  格式化带符号差值
├── class DigitRecognitionGUI                                 L246
│   ├── __init__(root, artifacts_root, device)                L249  初始化窗口和状态
│   ├── _configure_window() -> None                           L295  设置窗口尺寸和居中
│   ├── _configure_style() -> None                            L308  设置 ttk 样式
│   ├── _build_header() -> None                               L366  创建标题栏
│   ├── _build_notebook() -> None                             L390  创建两个页签
│   ├── _build_prediction_tab() -> None                       L414  创建单图预测页
│   ├── _build_comparison_tab() -> None                       L575  创建实验对比页
│   ├── _create_tree(parent, ...) -> Treeview                 L749  创建表格
│   ├── _display_batch_name(path) -> str                      L793  批次显示名
│   ├── _refresh_batches(initial=False) -> None               L800  刷新批次列表
│   ├── _on_batch_select(event) -> None                       L825  批次切换
│   ├── _load_summary(path, initial) -> None                  L832  加载 summary.json
│   ├── _load_run_records_from_histories(initial) -> None     L870  无 summary 时从 history 回退
│   ├── _clear_comparison(message) -> None                    L899  清空对比页
│   ├── _fill_group_tree(groups) -> None                      L911  填充汇总表
│   ├── _fill_delta_text(data) -> None                        L946  填充差值说明
│   ├── _populate_run_choices(records) -> None                L975  填充运行表和下拉框
│   ├── _best_run_label() -> str                              L1060 最佳准确率运行
│   ├── _best_checkpoint_label() -> str                       L1069 最佳权重
│   ├── _stage_text(stage) -> str                             L1079 阶段中文名
│   ├── _model_text(model) -> str                             L1084 模型名称
│   ├── _run_label(run) -> str                                L1088 运行显示文本
│   ├── _percent(value) -> str                                L1098 百分比格式
│   ├── _number(value, digits) -> str                         L1102 数字格式
│   ├── _choose_image() -> None                               L1108 选择本地图片
│   ├── _set_example_sets(sets) -> None                       L1121 设置示例集
│   ├── _apply_example_set(name) -> None                      L1145 应用示例集
│   ├── _on_example_set_change(event) -> None                 L1151 示例集切换
│   ├── _update_example_button() -> None                      L1163 更新示例按钮
│   ├── _example_position(path) -> (index, total)             L1177 示例序号
│   ├── _example_true_label(path) -> int                      L1187 示例真实标签
│   ├── _load_example() -> None                               L1196 切换到下一示例并预测
│   ├── _load_example_and_predict() -> None                   L1210 启动示例并预测
│   ├── _set_image(path) -> None                              L1220 设置并预览图片
│   ├── _predict() -> None                                    L1252 预测当前图片
│   ├── _get_model(checkpoint_path) -> (model, checkpoint)    L1322 缓存加载模型
│   ├── _on_figure_run_change(event) -> None                  L1339 切换图表运行
│   ├── _on_run_tree_select(event) -> None                    L1343 表格选择联动图表
│   ├── _show_figure(kind) -> None                            L1353 切换图表类型
│   ├── _refresh_figure(notify) -> None                       L1375 刷新图表预览
│   ├── _display_image(path, canvas, photo_attribute)         L1409 在 Canvas 显示图片
│   ├── _redraw_input_preview() -> None                       L1453 重绘输入预览
│   ├── _show_canvas_message(canvas, message) -> None         L1464 Canvas 提示文字
│   ├── _draw_probability_canvas() -> None                    L1483 绘制概率柱状图
│   └── _open_summary() -> None                               L1561 用系统程序打开 summary.md
└── launch_gui(artifacts_root, device) -> None               L1592 创建并运行 GUI 主循环
```

### 3.9 `src/utils.py`

```text
src/utils.py
├── current_timestamp() -> str                                L23   生成 YYYYMMDD-HHMMSS
├── make_run_dir(root, stage, model, seed) -> Path            L32   创建单次运行目录
├── make_batch_dir(root) -> Path                              L74   创建批量实验目录
├── save_json(path, data) -> None                             L106  写 UTF-8 JSON
├── load_json(path) -> Any                                    L126  读 UTF-8 JSON
├── collect_environment(device) -> dict                       L131  收集平台/PyTorch/CUDA/CPU 信息
├── save_installed_packages(path) -> None                     L165  写 pip 包版本清单
└── format_duration(seconds) -> str                           L190  格式化耗时
```

## 4. 核心调用逻辑

### 4.1 单组训练

```text
main.py train
└── run_train
    ├── resolve_device
    ├── set_global_seed
    ├── build_loader(train/test)
    ├── build_model / count_parameters
    ├── make_run_dir
    └── fit
        ├── save_json(config/env) / save_installed_packages
        ├── set_global_seed
        ├── 每个 epoch
        │   ├── set_epoch_seed
        │   ├── train_one_epoch
        │   │   ├── _move_batch_to_device
        │   │   └── forward / loss / backward / Adam
        │   └── save_checkpoint(epoch_XX.pt)
        ├── evaluate_loss_acc(test)
        └── save_checkpoint(final.pt) / save_json(history.json)
```

### 4.2 评估与单图预测

```text
main.py evaluate
└── evaluate_run
    ├── evaluate_checkpoints
    │   ├── load_model_from_checkpoint
    │   └── evaluate_loss_acc
    ├── plot_learning_curves
    ├── plot_conv_kernels          # CNN
    ├── plot_feature_maps          # CNN
    └── plot_misclassified

main.py predict
└── run_predict
    ├── resolve_device
    ├── load_model_from_checkpoint
    ├── preprocess_single_image
    ├── predict_single_image
    └── plot_prediction
```

### 4.3 批量实验

```text
main.py batch
└── run_batch
    ├── resolve_device
    ├── make_batch_dir
    ├── try_attempt
    │   └── _run_matrix
    │       └── 每个 stage/model/seed 启动独立子进程
    │           └── main.py train
    ├── CUDA OOM 时尝试 batch=64
    ├── auto 模式仍失败时整批转 CPU
    ├── _evaluate_runs
    │   └── 每个运行启动 main.py evaluate
    └── summarize_runs
        ├── collect_runs
        ├── build_summary
        ├── write_summary_csv
        └── write_summary_markdown
```

### 4.4 汇总

```text
main.py report
└── run_report
    └── summarize_runs
        ├── collect_runs
        ├── _group_summary
        ├── _cnn_mlp_deltas
        ├── _augmentation_deltas
        ├── write_summary_csv
        ├── write_summary_markdown
        └── save_json(summary.json)
```

### 4.5 GUI

```text
main.py gui
└── run_gui
    └── launch_gui
        └── DigitRecognitionGUI
            ├── _refresh_batches
            │   ├── _find_summary_files
            │   └── _load_summary
            │       ├── _fill_group_tree
            │       ├── _fill_delta_text
            │       ├── _populate_run_choices
            │       └── _set_example_sets
            ├── 单图预测
            │   ├── _choose_image / _load_example
            │   ├── _set_image
            │   └── _predict
            │       └── _get_model
            │           └── load_model_from_checkpoint
            ├── 示例切换
            │   ├── _on_example_set_change
            │   ├── _load_example
            │   └── _update_example_button
            └── 实验对比
                ├── _load_summary
                ├── _populate_run_choices
                ├── _show_figure
                └── _refresh_figure
```

## 5. 运行产物结构

```text
artifacts/<batch>/
├── batch_config.json
├── summary.csv / summary.md / summary.json
├── prediction_demo/
│   ├── input_digit.png
│   ├── prediction.png
│   └── sample.json
└── <attempt>/
    └── <timestamp_stage_model_seed>/
        ├── config.json
        ├── env.json
        ├── history.json
        ├── pip-freeze.txt
        ├── test_metrics.json
        ├── curves.png
        ├── kernels.png
        ├── feature_maps.png
        ├── misclassified.png
        ├── evaluation.json
        └── weights/
            ├── epoch_01.pt ... epoch_10.pt
            └── final.pt
```

## 6. 建议阅读顺序

```text
1. main.py                 先看 CLI 和调用入口
2. src/data.py             看数据如何进入模型
3. src/models.py           看 CNN/MLP 结构
4. src/train.py            看一次训练如何完成
5. src/evaluate.py         看指标和图表如何生成
6. src/report.py           看多种子结果如何汇总
7. src/gui.py              看结果如何展示
8. src/utils.py            最后看目录、JSON 和环境工具
```
