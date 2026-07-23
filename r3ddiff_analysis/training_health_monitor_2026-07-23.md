# R3D-Diff 训练健康监控

日期：`2026-07-23`

## 结论

本服务器容器没有可用的 systemd 或 cron：PID 1 是 `sshd`，`systemctl`
报告 offline，且没有 `crontab`。因此这里采用独立的低频守护进程，而不是安装一个
在当前容器中不会生效的 timer。

守护进程不接管、不重启也不修改训练。它只读检查：

- 目标 PID 的 Linux 启动时间与命令，避免 PID 重用造成误判；
- `nvidia-smi`/NVML 是否超时、报错或少卡；
- GPU 温度与 software thermal slowdown；
- runner 自身监控文件是否停止更新；
- 训练 PID 是否意外退出，以及状态文件/完成标记是否表明正常结束。

默认每 `30 s` 检查一次，连续两次失败才告警，因此 NVML 掉线通常在约
`30--60 s` 内被外部守护发现。进度文件默认 `180 s` 未更新视为停滞。相同告警
默认每 `30 min` 重发，恢复时另发恢复通知。

## 当前 Weather 作业

外部守护已经挂到：

```text
run_id: 20260723T061914Z
runner_pid: 239337
monitor_pid_after_final_restart: 312540
state: /root/.local/state/r3ddiff-training-monitor/weather-seed2021-standard-test-20260723T061914Z/
```

事件与标准输出分别写到：

```text
/root/.local/state/r3ddiff-training-monitor/weather-seed2021-standard-test-20260723T061914Z/events.jsonl
/root/.local/state/r3ddiff-training-monitor/weather-seed2021-standard-test-20260723T061914Z/monitor.log
```

当前尚未提供 QQ 或 webhook 参数，故已运行实例只会留下本地事件，不会产生远程
提醒。配置告警通道后需正常终止这个守护进程并重新运行启动脚本以加载配置；训练
本身不需要重启。

## QQ / webhook 配置

模板是 `configs/r3ddiff_training_monitor.env.example`。真实配置只能放在仓库外：

```bash
mkdir -p /root/.config/r3ddiff-monitor
cp configs/r3ddiff_training_monitor.env.example \
  /root/.config/r3ddiff-monitor/alert.env
chmod 600 /root/.config/r3ddiff-monitor/alert.env
```

OneBot v11-compatible QQ 机器人至少需要：

```text
MONITOR_ONEBOT_BASE_URL=http://机器人地址:端口
MONITOR_ONEBOT_ACCESS_TOKEN=访问令牌
MONITOR_QQ_GROUP_ID=QQ群号
```

私聊可改用 `MONITOR_QQ_USER_ID`，群聊和私聊也可以同时设置。守护进程调用
`send_group_msg` 或 `send_private_msg`。还可以设置 `MONITOR_WEBHOOK_URL`，接收
包含 `timestamp/job/host/event/severity/message/details` 的 JSON。

实际 token、群号、QQ 号和私有 webhook URL 禁止提交 Git，也不会写入事件日志。

## 外部 heartbeat

同机守护能够在训练仍运行而 NVML/驱动掉线时及时告警，但无法在整个 Pod、节点、
电源或网络同时中断后自己发消息。若需要覆盖这一层，QQ bot 或 heartbeat 接收端
应部署在另一台机器，并设置：

```text
MONITOR_HEARTBEAT_URL=https://外部监控服务/当前任务的心跳地址
```

当前守护每 `5 min` 访问一次该地址。外部服务应在丢失两到三个周期后通知 QQ，
从而补齐整机失联场景。

## 后续任务启动

每个新训练使用独立 `MONITOR_NAME` 和状态目录，设置目标 PID、run root、进度文件、
完成标记和状态文件后调用：

```bash
MONITOR_NAME=<唯一任务名> \
TARGET_PID=<runner-pid> \
RUN_DIR=<run-root> \
PROGRESS_FILE=<持续更新的日志或monitor文件> \
COMPLETION_MARKER=<正常完成标记> \
STATUS_FILE=<原子状态文件> \
EXPECTED_COMMAND_FRAGMENT=<runner脚本名> \
bash scripts/r3ddiff/start_training_health_monitor.sh
```

该守护进程只适合观察已经启动且具有明确身份/完成边界的任务。它不应被改造成
自动 CPU fallback、自动换卡或无审计重启器。
