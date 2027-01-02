---
title: SGLang Ascend · 服务启动、精度评测、性能压测与 PD 分离命令
description: 从启动昇腾容器到服务验证、GSM8K 精度评测、并发压测和单机双卡 PD 分离。
sidebar:
  label: 昇腾部署与压测
  order: 10
---

2026-12-28 更新 · Ascend 950 PR/DT · Bash · 持续维护

第一次使用按 **1 → 2 → 3** 跑通单卡服务，再选第 4 节测精度、第 5 节测性能。切换到第 6 节的 PD 分离后，客户端仍访问 `http://127.0.0.1:30000`，可以直接复用测试命令。

| 需要替换的值 | 本文示例 | 说明 |
| --- | --- | --- |
| 宿主机权重目录 | `/data/models/Qwen2.5-7B-Instruct` | 目录下直接包含 config.json、分词器和权重 |
| 容器可见设备 | `0,1` | 普通服务用逻辑卡 0，PD 分别用 0、1。只做单卡时可只映射一张 |
| 镜像 | `cann9.2.0-950-B051` | 取自[安装文档][install]的配套构建示例，非滚动最新版 |
| 服务模型名 | `qwen-local` | 对外的 API 名称，和容器内权重路径分开 |
| 结果目录 | `$HOME/sglang-runs` | 挂载到容器的 `/runs`，容器停止后保留 |

命令按官方文档和本地 SGLang 源码核对，尚未在目标机器上联调。不同版本的评测模块、Router 和图模式参数可能变化，先检查镜像内的 `--help`。示例使用单机回环地址，不对外开放推理服务。

## 1. 启动容器

### 1.1 宿主机检查设备和运行时

```bash
npu-smi info
docker info --format 'runtimes={{json .Runtimes}}'
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}'
df -h /data
```

确认分配给自己的设备空闲，Docker 运行时包含 `ascend`。若没有该运行时，先按[官方安装说明][install]配置 Ascend Docker Runtime 或显式映射设备。仅设置可见卡环境变量无法替代设备挂载。

### 1.2 宿主机创建常驻容器

```bash
export IMAGE=swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B051
export WEIGHTS=/data/models/Qwen2.5-7B-Instruct
export RUNS="$HOME/sglang-runs"
mkdir -p "$RUNS"
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}' > "$RUNS/image-digest.txt"

docker run -d --name sgl-ascend --runtime ascend --network host --shm-size=16g \
  -e ASCEND_VISIBLE_DEVICES=0,1 -e ASCEND_USE_FIA=1 \
  -e MODEL=/models/qwen -e SERVED=qwen-local -e BASE=http://127.0.0.1:30000 \
  --mount "type=bind,src=$WEIGHTS,dst=/models/qwen,readonly" \
  --mount "type=bind,src=$RUNS,dst=/runs" \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  --entrypoint /bin/bash "$IMAGE" -c 'exec sleep infinity'
docker exec -it sgl-ascend bash
```

已有同名容器时，停止状态用 `docker start sgl-ascend`，运行状态直接执行最后一行。模型、地址和 FIA 通过 Docker 注入，每个新终端都能读取。临时在 Bash 中 export 的变量只传给该终端的子进程。

### 1.3 容器内确认软件栈

```bash
npu-smi info
test -r "$MODEL/config.json" && echo "模型目录可读"
python3 - <<'PY'
import torch, torch_npu, sglang
print(torch.__version__, torch_npu.__version__, sglang.__file__)
print("visible NPUs:", torch.npu.device_count())
print(torch.arange(4, device="npu:0").square().cpu())
PY
python3 -m pip freeze | grep -Ei 'torch|sglang|sgl-|memfabric|transformers' | tee /runs/versions.txt
python3 -m sglang.launch_server --help > /runs/server-help.txt
```

期望平方结果为 `[0, 1, 4, 9]`。若设备数为 0，先排查驱动、容器运行时和挂载。若导入路径指向意外的源码树，先检查 PYTHONPATH。

## 2. 拉起普通推理服务

**终端 A，容器内**。先用单卡 TP1 跑通。保留前台进程，方便直接观察报错和按 Ctrl+C 退出。

```bash
set -o pipefail
python3 -m sglang.launch_server \
  --model-path "$MODEL" --served-model-name "$SERVED" \
  --device npu --attention-backend ascend \
  --base-gpu-id 0 --tp-size 1 \
  --host 127.0.0.1 --port 30000 \
  2>&1 | tee "/runs/server-$(date +%Y%m%d-%H%M%S).log"
```

双卡张量并行时改成 `--tp-size 2`，两张卡共同服务一个模型实例。PD 分离则运行两个角色不同的实例。先分别测量，避免把两种部署的卡数和吞吐混在一起。

| 常用参数 | 用途 |
| --- | --- |
| `--mem-fraction-static 0.80` | 调整静态内存预算。权重能装下但运行时缺工作区时可尝试降低，同时观察 KV 容量 |
| `--max-running-requests 16` | 限制同时执行的请求，定位高并发 OOM |
| `--chunked-prefill-size 4096` | 限制分块预填充规模，观察长输入对解码间隔的影响 |
| `--context-length 8192` | 限制上下文长度，测试前核对输入与输出 token 总预算 |

## 3. 健康检查与单请求验证

**终端 B**。在宿主机另开窗口执行 `docker exec -it sgl-ascend bash`，后续命令均在容器内运行。

```bash
curl -fsS --max-time 10 -o /dev/null -w 'health=%{http_code}\n' "$BASE/health"
curl -fsS "$BASE/v1/models" | python3 -m json.tool
curl -fsS --max-time 120 "$BASE/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$SERVED\",\"messages\":[{\"role\":\"user\",\"content\":\"只输出 17 加 25 的结果。\"}],\"temperature\":0,\"max_tokens\":32}" \
  | python3 -m json.tool
```

依次检查 HTTP 200、模型 ID 和 `choices[0].message.content`。期望答案为 42。若模型名不同，优先核对服务端的 `--served-model-name`。这一步只验证调用链，模型精度看下一节。

## 4. 精度评测

按[Ascend 精度评测指南][accuracy]使用 sgl-eval。若镜像未预装，在独立虚拟环境安装，避免修改服务端依赖。首次运行需能获取数据集，离线机器应提前准备缓存。

```bash
if ! command -v sgl-eval >/dev/null; then
  python3 -m venv /tmp/sgl-eval-venv
  /tmp/sgl-eval-venv/bin/python -m pip install sgl-eval
  export PATH="/tmp/sgl-eval-venv/bin:$PATH"
fi
sgl-eval run gsm8k --help
set -o pipefail
mkdir -p /runs/accuracy
cd /runs/accuracy
sgl-eval run gsm8k --model "$SERVED" --base-url "$BASE/v1" \
  --num-examples 10 --max-tokens 2048 2>&1 | tee "smoke-$(date +%s).log"
```

确认数据加载、输出解析和评分正常后，去掉样本限制做正式回归。

```bash
sgl-eval run gsm8k --model "$SERVED" --base-url "$BASE/v1" \
  --max-tokens 2048 2>&1 | tee "gsm8k-$(date +%s).log"
find . -name metrics.json -print
```

固定权重、分词器、聊天模板、评测器版本、样本范围、采样配置和输出上限。比较总题数、正确率、请求失败和截断数量。若 PD 模式分数下降，先选同一道失败题，在两种部署中比较完整响应和结束原因。10 道题的结果仅用于冒烟检查。

## 5. 在线性能压测

按[性能测试文档][perf]使用 `sglang.benchmark.serving`。以下选择 OpenAI Completions 后端，传入根地址，客户端会补上 `/v1/completions`。分词器读取本地权重目录。旧镜像若只有 `sglang.bench_serving`，先用该模块的帮助核对参数。

```bash
python3 -m sglang.benchmark.serving --help
mkdir -p /runs/perf
export MODE=single
set -o pipefail
bench_ascend() {
  local isl=$1 osl=$2 concurrency=$3 count=$4 tag
  tag="/runs/perf/${MODE}-in${isl}-out${osl}-c${concurrency}-$(date +%s)"
  python3 -m sglang.benchmark.serving \
    --backend sglang-oai --base-url "$BASE" \
    --model "$MODEL" --served-model-name "$SERVED" --tokenizer "$MODEL" \
    --dataset-name random --random-input-len "$isl" --random-output-len "$osl" \
    --random-range-ratio 1 --num-prompts "$count" --seed 42 \
    --max-concurrency "$concurrency" --request-rate inf \
    --output-file "$tag.jsonl" 2>&1 | tee "$tag.log"
}
bench_ascend 128 32 1 4
```

预热成功后，在同一终端逐档增加并发。换终端需重新定义函数。压测应使用自己的独占测试服务，精度评测与性能压测分开运行。

```bash
for c in 1 4 8 16 32; do
  bench_ascend 1024 128 "$c" 200 || break
done
bench_ascend 4096 64 8 100
bench_ascend 128 512 8 100
```

| 关注点 | 读哪些结果 |
| --- | --- |
| 长输入、短输出 | TTFT 首 token 延迟、输入吞吐、P99 排队时间（若可观测） |
| 短输入、长输出 | TPOT 每个后续 token 的平均耗时、ITL 相邻 token 间隔及其 P99 |
| 并发上限 | 请求成功数、请求吞吐、输出 token/s、端到端 P99 |
| 线上到达率 | 把 `--request-rate inf` 换成目标请求数/秒，观察队列是否持续增长 |

固定长度指生成负载的目标值，报告中还要核对实际输入、输出 token 数。相同卡数和输入分布下，找出满足延迟目标的最高吞吐档位。每档建议重复三次，保存原始 JSONL。

## 6. 单机双卡 PD 分离

以下沿用[官方 950 部署示例][install]中的 MemFabric-Hybrid 和 `sgl-router`。先停止第 2 节的普通服务，释放卡 0 和 30000 端口。两个 Worker 在**同一台宿主机、同一个容器**中运行，使用相同权重、模型名与传输配置。

| 角色 | 设备 | 端口 |
| --- | --- | --- |
| Router | CPU | 30000，客户端唯一入口 |
| Prefill | 逻辑卡 0 | 30001，另用 8995 引导 KV 传输 |
| Decode | 逻辑卡 1 | 30002 |
| MemFabric 配置存储 | Prefill 侧 | 8996，两个 Worker 指向同一地址 |

### 6.1 检查组件并保存公共参数

```bash
python3 -c 'import memfabric_hybrid, torch_npu, torch; print(torch.npu.device_count())'
sgl-router --help | grep -E 'worker-urls|model-id|no-tokenizer'
cat > /runs/pd-env.sh <<'SH'
export ASCEND_MF_STORE_URL=tcp://127.0.0.1:8996
export ASCEND_MF_TRANSFER_PROTOCOL=device_urma
common=(--model-path "$MODEL" --served-model-name "$SERVED"
        --device npu --attention-backend ascend --tp-size 1
        --disaggregation-transfer-backend ascend --host 127.0.0.1)
SH
```

设备数应至少为 2。若 Router 不支持 `--worker-urls`，先核对镜像版本，避免将新版自动识别角色的启动方式与旧版显式指定角色的参数混用。

### 6.2 终端 A 启动 Prefill

```bash
source /runs/pd-env.sh
python3 -m sglang.launch_server "${common[@]}" \
  --disaggregation-mode prefill --disaggregation-bootstrap-port 8995 \
  --base-gpu-id 0 --port 30001 2>&1 | tee /runs/prefill.log
```

### 6.3 终端 B 启动 Decode

```bash
source /runs/pd-env.sh
python3 -m sglang.launch_server "${common[@]}" \
  --disaggregation-mode decode --base-gpu-id 1 --port 30002 \
  2>&1 | tee /runs/decode.log
```

### 6.4 终端 C 启动 Router

```bash
sgl-router --model-id "$SERVED" --no-tokenizer \
  --worker-urls http://127.0.0.1:30001 http://127.0.0.1:30002 \
  --host 127.0.0.1 --port 30000 2>&1 | tee /runs/router.log
```

### 6.5 终端 D 验证与压测

```bash
curl -fsS --max-time 10 -o /dev/null -w 'ready=%{http_code}\n' "$BASE/readiness"
tail -n 20 /runs/{prefill,decode,router}.log
```

等 Router 返回 200，再执行第 3 节的聊天请求和第 4 节的精度检查。复制第 5 节函数后设置 `export MODE=pd`，复用相同的压测参数。对照双卡 TP2 时用 `MODE=tp2`。Router 注册成功只说明角色可用，实际生成请求才能检查 KV 传输链路。

**多机调整**：将 Worker 监听地址、Router 目标和配置存储地址换成各机器能互访的内网地址。每台机器按本机可见设备设置逻辑卡号。确认管理网、设备互联、引导端口和动态通信端口均满足部署要求。A3 的传输协议请参照对应芯片的部署页。

## 7. Ascend 环境变量速查

以下变量按用途选用，启动前设置。故障定位结束后恢复基线再测性能。详细取值以[环境变量参考][env]及镜像源码为准。

| 变量 | 示例 | 使用时机 |
| --- | --- | --- |
| `ASCEND_VISIBLE_DEVICES` | `0,1` | 创建容器时交给 Ascend Runtime，控制映射的设备 |
| `ASCEND_RT_VISIBLE_DEVICES` | `0` | 进程级可见设备筛选。PD 已使用 base-gpu-id 时不要重复筛选造成编号错位 |
| `ASCEND_USE_FIA` | `1` | 本文 950 镜像按安装指南开启融合注意力 |
| `SGLANG_SET_CPU_AFFINITY` | `1` | 测试绑核收益，检查容器 CPU 配额和 NUMA 拓扑 |
| `ASCEND_MF_STORE_URL` | `tcp://127.0.0.1:8996` | 单机 PD 共用的配置存储地址 |
| `ASCEND_MF_TRANSFER_PROTOCOL` | `device_urma` | 950 的 PD 传输协议，按设备和 MemFabric 版本选择 |
| `HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` | 实际网卡名 | 分别选择 HCCL、Gloo 的通信网卡。先查路由 |
| `HCCL_BUFFSIZE` | 按通信组需求设置 | HCCL 通信缓冲区大小，单位 MB。调大前核对显存余量 |
| `PYTORCH_NPU_ALLOC_CONF` | `expandable_segments:True` | 适配版本上排查动态形状造成的显存碎片 |
| `ASCEND_LAUNCH_BLOCKING` | `1` | 仅定位异步错误，启用后会改变执行时序 |
| `SGLANG_TORCH_PROFILER_DIR` | `/runs/traces` | 启动服务前指定采集目录，仍需主动触发采集 |

```bash
ip -br addr
env | grep -E '^(ASCEND_(RT_)?VISIBLE_DEVICES|ASCEND_USE_FIA|ASCEND_LAUNCH_BLOCKING|HCCL_SOCKET_IFNAME|GLOO_SOCKET_IFNAME|HCCL_BUFFSIZE|SGLANG_SET_CPU_AFFINITY)='
unset ASCEND_LAUNCH_BLOCKING
```

## 8. 排障、停止和更新记录

| 现象 | 先检查 |
| --- | --- |
| 容器内无卡 | 宿主机 `npu-smi info`、Docker runtime、容器内设备数 |
| 启动时参数无法识别 | 对照 `/runs/server-help.txt` 与镜像版本，检查调用的是哪套 Python |
| 端口能连但生成超时 | 先发短请求，再对照 Worker 的首条异常。PD 额外检查 Store、引导端口和 KV 传输日志 |
| 压测数值异常 | 服务是否仍在编译或预热、实际输出长度、失败请求、同步调试变量以及其他卡上进程 |

在各服务终端按 Ctrl+C 停止，PD 先停 Router，再停 Worker。需要停止整个容器时在宿主机执行：

```bash
docker stop sgl-ascend
```

下次使用时执行 `docker start sgl-ascend`，进入容器后重新启动服务。服务由 `docker exec` 启动，日志看 `/runs` 中的文件。

### 后续追加模板

复制下面的记录分别保存不同镜像、芯片和模型的结果。保留已验证的旧配置，注明新命令替换了哪些参数。

```text
日期 / 维护人 / 状态（待验证、已验证、已失效）
芯片 / 卡数 / 驱动 / CANN / 镜像 digest / SGLang commit
模型与权重版本 / 精度 / TP / PD 拓扑
相对基线改动的命令和环境变量
精度集 / 样本数 / 得分 / 失败与截断数
输入输出长度 / 并发 / 请求速率 / 成功数 / TTFT P99 / ITL P99 / 输出 token/s
日志与结果文件 / 已知限制 / 上游链接
```

[install]: https://docs.sglang.io/docs/hardware-platforms/ascend-npus/getting-started/installation
[accuracy]: https://docs.sglang.io/docs/hardware-platforms/ascend-npus/evaluation/accuracy_evaluation
[perf]: https://docs.sglang.io/docs/hardware-platforms/ascend-npus/evaluation/performance_testing
[env]: https://docs.sglang.io/docs/hardware-platforms/ascend-npus/reference/environment_variables
