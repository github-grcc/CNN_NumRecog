# 2.5 分钟核心代码讲解

## 1. 讲解目标

2.5 分钟不逐行读代码，只讲清四条主线：

1. 程序从哪里进入；
2. 数据如何保证 CNN/MLP 公平对比；
3. 模型如何训练和保存；
4. 12 组实验如何批量运行、评估并汇总。

建议打开 `main.py`、`src/data.py`、`src/models.py`、`src/train.py` 和 `main.py` 的 `run_batch` 部分。

## 2. 时间分配

| 时间 | 内容 | 主要代码 |
| --- | --- | --- |
| 0:00–0:15 | 项目目标与入口 | `main.py` |
| 0:15–0:50 | 数据与模型 | `src/data.py`、`src/models.py` |
| 0:50–1:35 | 训练主循环 | `src/train.py` |
| 1:35–2:10 | 批量实验与评估 | `main.py` 的 `run_batch` |
| 2:10–2:30 | 结果与总结 | `src/evaluate.py`、`src/report.py` |

## 3. 可直接照读的讲稿

讲稿约 530 字，按正常语速约 2.5 分钟；代码演示动作不计入讲稿长度。

### 0:00–0:15 开场

> 项目比较参数量接近的 CNN 和 MLP；入口是 `main.py`，支持训练、评估、预测、批量实验和 GUI。

演示动作：打开 `main.py`，指一下 `build_parser`。

### 0:15–0:50 数据与模型

> 数据侧用同一个 `shuffle_seed` 保证样本顺序，每轮 `set_epoch_seed` 并固定 `num_workers=0`，让两个模型获得相同增强参数。CNN 两层卷积池化后为 1568→64→10，105,866 参数；MLP 为 784→133→10，105,745 参数，只差 121 个。

演示动作：

- `src/data.py`：指向 `build_loader` 和 `set_epoch_seed`；
- `src/models.py`：指向 `CNN` 和 `MLP`。

### 0:50–1:35 训练主循环

> 训练核心是 `src/train.py` 的 `fit`：固定设备和种子，逐 epoch 调用 `train_one_epoch`，完成前向、损失、反向和 Adam 更新，并保存权重。结束后测试并写 `final.pt`、`history.json`，同时记录资源和耗时。

演示动作：

- 打开 `fit`，指向 epoch 循环、`set_epoch_seed`、`train_one_epoch` 和 `save_checkpoint`；
- 不必展开具体层代码。

### 1:35–2:10 批量实验与评估

> `run_batch` 按阶段、模型、种子启动 12 个独立子进程；显存不足时尝试 batch 64，仍失败转 CPU。训练后自动评估曲线、卷积核、特征图和错分样本，并用 `summarize_runs` 汇总均值和差值。

演示动作：

- 打开 `run_batch`，指向 `try_attempt` 和 `_evaluate_runs`；
- 打开 `src/report.py` 的 `summarize_runs`，说明汇总输出。

### 2:10–2:30 结果与总结

> 正式结果：基础 CNN 98.99%、MLP 97.76%；增强后 99.10%、98.08%。参数接近时，卷积仍更擅长利用图像空间信息。

收尾：回到项目目录或结果汇总页，结束讲解。

## 4. 代码展示顺序

```text
1. main.py build_parser          六个子命令入口
2. src/data.py build_loader      数据顺序
3. src/data.py set_epoch_seed    增强同步
4. src/models.py CNN / MLP       结构对比
5. src/train.py fit              训练主循环
6. main.py run_batch             12 组调度
7. src/evaluate.py evaluate_run  图表产出
8. src/report.py summarize_runs  汇总
```

## 5. 一页速查

| 问题 | 一句话回答 |
| --- | --- |
| 入口在哪里？ | `main.py` 的 `main()` 分发六个子命令 |
| 如何保证公平？ | 相同 `shuffle_seed` + 每轮 `set_epoch_seed` + `num_workers=0` |
| CNN 怎么构成？ | 两个卷积池化块，1568→64→10，105,866 参数 |
| MLP 怎么构成？ | 784→133→10，105,745 参数 |
| 一次训练做什么？ | `fit` 循环 epoch，训练、计时、保存权重、末轮测试 |
| 12 组怎么跑？ | `run_batch` 串行启动独立子进程，自动评估和汇总 |
| 结果在哪里看？ | `artifacts/` 的图片、`summary.md` 和 GUI 的“实验对比”页 |
| 显存不足怎么办？ | 先用 batch size 64 重跑，`auto` 仍失败则整批转 CPU |

## 6. 备用问答

**为什么 MLP 隐藏层是 133？**

为了让 MLP 参数量接近 CNN：105,745 对 105,866，只差 121 个参数。

**为什么增强阶段要固定 `num_workers=0`？**

RandomAffine 在主进程中使用全局随机状态；这样 CNN 和 MLP 才能对同一张图得到相同变换。多进程会增加 worker 间的种子同步复杂度。

**为什么批量实验不并行跑 12 组？**

实验要求每组在独立进程中依次运行，同时避免多组争抢 CPU/GPU 影响耗时和资源统计。

**评估和训练如何分开？**

`fit` 只负责训练和末轮测试；`evaluate.py` 另行加载每一轮权重，生成测试曲线和可视化，保证绘图不混入训练计时。
