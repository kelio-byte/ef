# GPU占用与alive维护

所有通用GPU锁、占用状态和alive运行记录统一放在本目录的 `state/` 下。原 `old_spe_500k_controller_20261125` 运行目录已退役；历史实验的原始配置和冻结源码保留当时的路径。

训练、推理或评估前确认独立守护运行正常，并在共享锁下登记任务。使用冻结启动器时，将 `EFRETRO_GPU_LOCK_DIR` 设为仓库下 `alive/state/` 的绝对路径，不要重建退役目录。对已经启动但没有自动交接的任务，另挂独立 watcher；仅修改启动器不会影响运行中的进程。任务结束或失败后确认对应 GPU 恢复单个 `alive`，不要中断其他卡的进程。

守护程序为 `alive_maintenance.py`，由本目录 `supervisor.ini` 中的独立服务管理。它每5秒检查一次两张GPU：

- 有登记且仍存活的训练、推理进程时保留GPU租约，包括CUDA尚未初始化的启动阶段。
- 未登记的GPU计算进程仍在运行时等待。
- 空闲GPU已有一个alive时沿用；没有alive时启动本目录对应的 `alive-0.py` 或 `alive-1.py`。
- GPU交接锁被持有时等待，避免与训练启动同时争抢GPU；发现重复alive时记录错误，不继续加进程。

| 文件 | 用途 |
|---|---|
| `gpu0.lock`、`gpu1.lock` | 训练、推理与守护共用的交接锁 |
| `gpu0.json`、`gpu1.json` | 当前工作进程与GPU租约 |
| `alive_gpu0.json`、`alive_gpu1.json` | 当前alive或实际工作状态 |
| `maintenance.json` | 守护PID、进程身份、心跳和两张卡状态 |
| `maintenance.log`、`alive_gpu*.log` | 守护状态变化与alive输出 |
| `supervisor.ini`、`supervisord.*` | 独立服务配置及进程记录 |
| `*restoration*.json` | 历次人工恢复的历史记录，当前状态以 `maintenance.json` 为准 |

查看实时状态：

```bash
/root/autodl-tmp/new_env/bin/python -B alive/alive_maintenance.py status
/bin/supervisord -c alive/supervisor.ini ctl status
```

需要手动启动服务时执行 `/etc/autodl-efretro-alive.sh`，重复执行不会创建第二个服务。平台启动容器时会通过 `/init/bin/customer.cmd.sh` 调用 `/etc/autodl*.sh`，该脚本据此恢复守护；守护退出后由独立supervisord重启。当前会话已验证守护运行、自动补回alive和重复启动保护；容器重启恢复尚未通过真实重启验证。

启动器和评测队列都应使用 `alive/state/` 下的共享锁。冻结代码通过 `EFRETRO_GPU_LOCK_DIR` 接收当前交接路径，不改动已有实验的模型、冻结源码和采样设置。工作运行时不要删除本目录或锁文件。
