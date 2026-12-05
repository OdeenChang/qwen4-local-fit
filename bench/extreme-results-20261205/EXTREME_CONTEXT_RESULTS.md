# Qwen4-35B-A3B 极限上下文复测（2026-12-05）

## 结论

旧的“128K = 36.02 tok/s”数据口径有误：旧脚本虽然分配了 131072 token 上下文，但实际只输入了 **163 token**，再生成 127 token；它不是填满 128K 后的解码速度。

本次用 `llama-bench -d 130944 -p 0 -n 128` 先建立 130944 token 的预填充上下文，再独立生成 128 token（总上下文 131072）。真实满 128K 解码约为 **19.35–19.44 tok/s**。

## 测试环境

- GPU：RTX 5060 Laptop，总显存 7705 MiB
- CPU：Intel Core i7-14650HX，12 线程
- 模型：Qwen4-35B-A3B UD-IQ2_XXS，56,376,690,560 参数，模型文件 23,385,775,616 bytes
- llama.cpp：b12973，commit `59b716523`，CUDA 12.8
- KV cache：K/V 均为 Q8_0；Flash Attention 开启
- Engram：`--lazy-mode auto` / `-lzm auto`
- `-ngl 99`：非专家张量放 GPU；MoE 专家按 `-ot` 分配
- 所有结果均为 **单次、无预热、`-r 1` 探索性测试**，发布前应重复测试

## 独立解码：13 层专家放 GPU

这里使用 `-d` 建立预填充深度，再生成 128 token；表中速度是 `llama-bench` 的生成阶段 `avg_ts`，不是 prefill 或混合吞吐。

| 预填充深度 | 含输出的总上下文 | 解码速度 | 峰值整卡显存 | 最低剩余显存 |
|---:|---:|---:|---:|---:|
| 4,096 | 4,224 | 42.8865 tok/s | 5,871 MiB | — |
| 32,640 | 32,768 | 36.4650 tok/s | 6,268 MiB | 1,438 MiB |
| 65,408 | 65,536 | 26.1689 tok/s | 6,709 MiB | 998 MiB |
| 130,944 | 131,072 | 19.4432 tok/s | 7,587 MiB | 119 MiB |

## 满 128K：专家放置对照

| 测试模式 | MoE 专家放置 | 结果 | 峰值整卡显存 |
|---|---|---:|---:|
| 独立解码 `-d 130944 -n 128` | 全部 CPU | 19.3513 tok/s | 4,967 MiB |
| 独立解码 `-d 130944 -n 128` | 前 13 层 GPU，其余 CPU | 19.4432 tok/s | 7,587 MiB |
| 提示+生成 `-pg 130944,128` | 全部 CPU | 233.24 s；混合吞吐 561.97 tok/s | 4,989 MiB |
| 提示+生成 `-pg 130944,128` | 前 13 层 GPU，其余 CPU | 165.96 s；混合吞吐 789.77 tok/s | 7,610 MiB |

注意：`-pg` 的 `avg_ts` 是 prompt + generation 的混合吞吐，**不能称为解码速度**。

满 128K 时，13 层 GPU 专家与全 CPU 专家的解码几乎相同；额外 GPU 专家主要缩短长提示的 prefill。此时解码瓶颈已主要转到长上下文相关计算/访存，而不是 MoE 专家传输。

## 显存边界

- **13 层 GPU 专家：成功**。满 128K 独立解码峰值 7,587 MiB，最低只剩 119 MiB；`-pg` 最低只剩 96 MiB，余量很小。
- **14 层 GPU 专家：失败**。创建 prefill compute buffer 时 CUDA OOM：
  - `cudaMalloc failed: out of memory`
  - `failed to allocate compute pp buffers`

因此，在本次软件版本、参数和桌面后台占用下，观察到的边界是 **13 层可跑、14 层不可跑**。这不是 131072 上下文本身的失败；改变 batch、KV 类型或后台显存占用后，边界可能变化。

## 为什么旧测试显存低

全专家 CPU 配置本来就只把非专家计算和 KV cache 等放在 GPU，所以显存低不代表模型没运行。满 128K 全专家 CPU 测试实际：

- 进程峰值 RSS：约 11.42 GiB
- 进程磁盘读取：约 12.03 GiB
- GPU 峰值利用率：87%
- 正常返回码：0，并输出有效 benchmark JSON

旧数据异常的直接原因是 **短提示被标成 128K**，不是 Ubuntu 杀掉了测试，也不是模型没加载。

## 自动结束高资源进程功能

已关闭并禁用 Ubuntu 用户态 `systemd-oomd.service` 和 `systemd-oomd.socket`；最终检查二者均为 `inactive` / `disabled`。本轮没有残留 benchmark 进程，也未发现本轮新增的内核 OOM 或 NVIDIA Xid 日志。

只关闭了用户态自动清理服务；内核最后防线的 OOM killer 没有关闭。

如需恢复：

```bash
sudo systemctl enable --now systemd-oomd.socket systemd-oomd.service
```

## 原始数据

- 测试脚本：`../run_extreme_context.py`
- 每组的 `.json`：参数、返回码、耗时、遥测摘要及 llama-bench 原始记录
- `.stdout.log` / `.stderr.log`：原始输出
- `.samples.jsonl`：0.25 秒间隔的显存、内存和进程 I/O 曲线
