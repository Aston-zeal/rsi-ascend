# 通过 FRP/STCP 使用 SSH 执行器

目标文件中 SSH 的 host 和 port 指向本地 visitor 的监听地址。SSH 会话经 visitor、FRP 服务端和远端 proxy 到达 sshd。PD 进程彼此通信使用的地址和网卡则配置在 base.env.LOCAL_IP 和 base.env.NIC_NAME 中。

## 配置隧道

在私有 frpc 配置中，远端使用 STCP proxy 且 localPort 指向 sshd 端口。本地 visitor 的 serverName 与远端 proxy 的 name 一致，两端使用相同的 secretKey。visitor 的 bindAddr 设为回环地址，bindPort 选本机可用端口。FRP 服务地址、端口、认证信息和服务名由部署环境提供。

本机可通过 PowerShell 检查监听并测试已配置的隧道。先在本机设置对应的环境变量。

```powershell
Get-NetTCPConnection -LocalPort $env:RSI_VISITOR_PORT -State Listen
ssh -p $env:RSI_VISITOR_PORT -l $env:RSI_SSH_USER 127.0.0.1
```

首次登录前核对远端主机指纹。若 TCP 已监听但 SSH 握手超时，检查远端 proxy 注册状态、服务名、密钥和 sshd 的监听端口。

## 配置 rsi-ascend

将 examples 下的目标模板复制到仓库根目录的 target.local.yaml。在该本机文件里设置 executor.ssh.host 为回环地址，port 为 visitor 的实际监听端口，user 为远端登录账号，remote_work_dir 为有写入权限的目录。密码认证通过 executor.ssh.password_env 指定的环境变量读取。需要提权的部署操作遵循远端账户的 sudo 配置。

```powershell
rsi-ascend check --target target.local.yaml --config-only
```

配置检查在本地运行。真实连接参数、frpc 配置和凭据保存在使用者自己的环境里。
