---
layout: post
title: "dhclient hook 中关闭的标准输出如何污染命令替换"
tags: dhclient bash shell file-descriptor
date: 2026-10-22
---

* TOC
{:toc}

## 问题现象

一个 `dhclient` exit hook 开启了执行跟踪，并在后台循环读取节点编号：

```bash
#!/bin/bash
set -x

sync_identity() {
    local identity
    local new_identity

    while true; do
        if new_identity=$(grep -s --line-regexp '[[:digit:]]\+' /path/to/id); then
            if [[ "$new_identity" != "$identity" ]]; then
                sed -i "s/^ITEM_ID.*/ITEM_ID = '$new_identity'/" /path/to/config \
                    >/dev/null 2>&1
                identity=$new_identity
            fi
        fi
        sleep 5
    done
}

sync_identity &
```

正常启动网络时，它能把配置中的 `ITEM_ID = 'master'` 改为数字。系统时间向后跳变后，发行版提供的 `dhclient` 会重新处理租约并再次调用 `dhclient-script`；第二次 hook 明明也经历了 `identity` 从空值到数字的变化，配置却仍是 `master`。

问题不在缓存判断。第二次赋值后，`new_identity` 实际上不再只是数字 `6`，而是类似下面的多行字符串：

```text
++ grep -s --line-regexp '[[:digit:]]\+' /path/to/id
6
```

因此 `new_identity != identity` 仍然成立，`sed` 也确实执行了；但展开后的 `sed` 表达式被换行拆坏，错误又被 `>/dev/null 2>&1` 隐藏，配置自然没有改变。随后，污染后的值还被写进了 `identity`，让现象更难理解。

## 最小复现

下面的例子不依赖 DHCP、systemd 或任何业务文件。

保存为 `minimal-hook`：

```bash
#!/usr/bin/env bash
set -x

: "${RESULT_LOG:?}"
: "${CONFIG:?}"
: "${LABEL:?}"

# 即使 1、2 已关闭，也保留一个专门用于展示结果的描述符。
exec 3>>"$RESULT_LOG"

for fd in 0 1 2; do
    if [[ -e "/proc/$BASHPID/fd/$fd" ]]; then
        state=open
    else
        state=closed
    fi
    printf '%s: fd %d is %s\n' "$LABEL" "$fd" "$state" >&3
done

identity=
new_identity=$(printf '%s\n' 6)
printf '%s: new_identity=%q\n' "$LABEL" "$new_identity" >&3

if [[ "$new_identity" != "$identity" ]]; then
    sed -i "s/^ITEM_ID.*/ITEM_ID = '$new_identity'/" "$CONFIG" \
        >/dev/null 2>&1
    identity=$new_identity
fi

printf '%s: ' "$LABEL" >&3
grep '^ITEM_ID' "$CONFIG" >&3
```

保存为 `run-demo`，并和 `minimal-hook` 放在同一目录：

```bash
#!/usr/bin/env bash
set -eu

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
demo_dir=$(mktemp -d)
trap 'rm -rf -- "$demo_dir"' EXIT

config=$demo_dir/config
result_log=$demo_dir/result.log

printf "ITEM_ID = 'master'\n" >"$config"
RESULT_LOG=$result_log CONFIG=$config LABEL=normal \
    "$script_dir/minimal-hook" 2>/dev/null

printf "ITEM_ID = 'master'\n" >"$config"
RESULT_LOG=$result_log CONFIG=$config LABEL=closed \
    bash -c 'exec 1>&- 2>&-; exec "$1"' _ "$script_dir/minimal-hook"

cat "$result_log"
```

执行：

```bash
chmod +x minimal-hook run-demo
./run-demo
```

关键输出如下：

```text
normal: fd 0 is open
normal: fd 1 is open
normal: fd 2 is open
normal: new_identity=6
normal: ITEM_ID = '6'
closed: fd 0 is open
closed: fd 1 is closed
closed: fd 2 is closed
closed: new_identity=$'++ printf \'%s\n\' 6\n6'
closed: ITEM_ID = 'master'
```

这也直接排除了“局部变量初始值不是空”或“没有进入 `sed` 分支”的解释。

## 为什么关闭 fd 1、2 会让 `$()` 收进 stderr

通常，命令替换 `value=$(command)` 只捕获 `command` 的标准输出，标准错误不会进入 `value`。这里并不是 Bash 突然改变了 `$()` 的语义，而是创建管道时恰好复用了已经空出来的文件描述符。

在 Linux 中，`pipe()` 返回当前进程中两个最小的可用文件描述符。假设 fd 0 仍然打开，而 fd 1、2 已经关闭，Bash 为命令替换创建管道时会得到：

```text
pipe_read  = 1
pipe_write = 2
```

命令替换的子进程随后执行等价于：

```c
dup2(pipe_write, STDOUT_FILENO);  /* dup2(2, 1) */
```

于是 fd 1 和 fd 2 都指向管道写端。Bash 还必须避免误关标准描述符：因为原管道写端的编号正好是 `STDERR_FILENO`，它不会再执行 `close(2)`。最终的关系是：

```text
fd 1 ─┐
      ├──> 命令替换管道的写端 ───> 父 shell 读取为变量值
fd 2 ─┘
```

`set -x` 默认把执行轨迹写到 stderr。此时 stderr 已经和 stdout 指向同一根命令替换管道，所以轨迹与 `printf` 或 `grep` 的正常结果一起被父 shell 读入变量。

GNU Bash 5.0 的 `subst.c:command_substitute()` 正好包含针对这种情况的注释和保护逻辑：标准输入、输出或错误关闭时，管道端点可能取得 0、1、2，关闭管道端点时不能再把作为标准描述符使用的端点关掉。`print_cmd.c` 则表明未设置 `BASH_XTRACEFD` 时，xtrace 默认写到 stderr。可对照 [GNU Bash 的 `subst.c`](https://git.savannah.gnu.org/cgit/bash.git/tree/subst.c?h=bash-5.0) 和 [`print_cmd.c`](https://git.savannah.gnu.org/cgit/bash.git/tree/print_cmd.c?h=bash-5.0)。

可以用一个单行命令单独观察变量污染：

```bash
bash -c 'exec 3>&1; set -x; exec 1>&- 2>&-; v=$(printf "%s\n" 6); printf "v=%q\n" "$v" >&3'
```

输出：

```text
+ exec
v=$'++ printf \'%s\n\' 6\n6'
```

所以更准确的表述不是“`$()` 会捕获 stderr”，而是“关闭的 1、2 被命令替换管道复用后，stdout 和 stderr 意外汇合到了同一管道”。只关闭 fd 2、但 fd 1 正常时，管道通常取得 2、3；后续 `dup2(3, 1)` 并不会让 fd 2 指向管道写端，也就不会产生相同结果。

## 为什么第二次 dhclient 调用会关闭 fd 1、2

这里有两个发行版补丁共同参与，并非 ISC DHCP 4.4.2 的纯上游行为。

### close-on-exec 补丁

ISC 上游的 `detach()` 会关闭 0、1、2，再依次打开三次 `/dev/null`，让标准描述符保持有效。Red Hat/Fedora 的补丁 `Make sure all open file descriptors are closed-on-exec for SELinux` 把这些调用改为：

```c
open("/dev/null", O_RDWR | O_CLOEXEC);
open("/dev/null", O_RDWR | O_CLOEXEC);
open("/dev/null", O_RDWR | O_CLOEXEC);
```

同一补丁还给程序启动阶段用于补齐 0、1、2 的 `/dev/null` 增加了 `O_CLOEXEC`。补丁可见 [Fedora dhcp 的 0008 补丁](https://src.fedoraproject.org/rpms/dhcp/blob/f31/f/0008-Make-sure-all-open-file-descriptors-are-closed-on-ex.patch)。上游实现可与 [ISC DHCP 4.4.2 的 `client/dhclient.c`](https://github.com/isc-projects/dhcp/blob/v4_4_2/client/dhclient.c) 对比。

`O_CLOEXEC` 不会在 `fork()` 时关闭描述符。它设置的是 `FD_CLOEXEC`：子进程先继承 fd，等它调用 `execve()` 装载 `dhclient-script` 时，内核才关闭相应 fd。父 dhclient 仍然保留自己的三个 `/dev/null` 描述符。

节点上的运行态证据也符合这个实现。dhclient 的 `/proc/PID/fd/{0,1,2}` 都指向 `/dev/null`，而 `/proc/PID/fdinfo/{0,1,2}` 中的 flags 都包含 `O_CLOEXEC`。第二次 hook 进程中则看不到 fd 1 和 fd 2。

本次环境没有启用源码仓库，无法直接下载该发行版 RPM 对应的 SRPM，所以不能仅凭包名断言其补丁文件与 Fedora 版本逐字相同。不过二进制中的时间跳变日志、运行中 fd 的 `O_CLOEXEC` 标志、两次 hook 的描述符差异，都与上述两个补丁的代码和时序一致；这里判断的是已由运行态验证的行为，而不是只按发行版血缘猜测。

### 时间跳变补丁与两次 hook 的时序

另一个 Red Hat/Fedora 补丁会检测系统时间跳变，并打印：

```text
System time has been changed. Unable to use existing leases. Restarting
```

然后让客户端重新进入租约处理流程。这个字符串不在 ISC DHCP 4.4.2 上游源码中，可见发行版的 [`Detect system time changes` 补丁](https://src.fedoraproject.org/rpms/dhcp/blob/f31/f/0024-Detect-system-time-changes.patch)。

两次 hook 所处的时机不同：

```text
dhclient 启动
  │
  ├─ 获取租约，第一次 execve(dhclient-script)
  │    1、2 仍是启动时继承的日志/终端描述符
  │
  ├─ detach()
  │    关闭 0、1、2
  │    用带 O_CLOEXEC 的 /dev/null 重新占用 0、1、2
  │
  ├─ 系统时间跳变，发行版补丁触发重新处理租约
  │
  └─ 第二次 execve(dhclient-script)
       内核因 FD_CLOEXEC 关闭 0、1、2
       hook 启动时没有 stdout/stderr
```

上游 `dhclient.c` 的租约绑定路径也是先 `script_go()`、后 `detach()`；`script_go()` 只是 `fork()` 后 `execve()` 脚本，并不会主动修复标准描述符。因此第一次调用正常、daemonize 后的再次调用异常，恰好由上述时序决定。

原 hook 又使用了 `sync_identity &`。非交互 Bash 在 job control 关闭且异步命令没有显式标准输入重定向时，会让后台命令从 `/dev/null` 读取。因此实际观察中，后台循环的 fd 0 又出现为 `/dev/null`，但 Bash 不会顺便补齐 fd 1、2。这解释了为何 `/proc/后台PID/fd` 显示“0 存在，1、2 不存在”，并不与 dhclient 的三个 close-on-exec 描述符矛盾。

## 如何确认

不要只看脚本源码中的重定向；直接查看出问题进程实际继承了什么：

```bash
pid=12345
for fd in 0 1 2; do
    if [[ -e /proc/$pid/fd/$fd ]]; then
        printf 'fd %s -> ' "$fd"
        readlink "/proc/$pid/fd/$fd"
    else
        printf 'fd %s is closed\n' "$fd"
    fi
done
```

在 shell 的函数、子 shell 和命令替换中，诊断当前 Bash 进程应优先使用 `BASHPID`。`$$` 通常保持为启动主 shell 的 PID，在子 shell 中不一定随实际进程变化，容易查看错 `/proc` 目录。

还可以用 `strace` 查看管道端点的分配和复制：

```bash
strace -f -e trace=pipe,pipe2,dup2,close,execve \
    bash -c 'exec 1>&- 2>&-; v=$(printf "%s\n" 6)'
```

不同 Bash 和 libc 版本显示的具体系统调用可能略有差异，关注点是管道是否取得 fd 1、2，以及子进程是否把管道写端复制到了 fd 1。

## 修复方式

针对这个 hook，最小修复是把产生值的命令放入一个整体重定向 stderr 的命令组：

```bash
if new_identity=$( {
    grep -s --line-regexp '[[:digit:]]\+' /path/to/id
} 2>/dev/null); then
    # 使用 new_identity
fi
```

关键是重定向作用于命令组，而不只是内部的简单命令。下面这种写法在本问题中仍可能被污染：

```bash
new_identity=$(grep -s --line-regexp '[[:digit:]]\+' /path/to/id 2>/dev/null)
```

Bash 会在执行简单命令的重定向生效前输出该命令的 xtrace；命令组的 stderr 重定向则会先建立，再执行并跟踪组内命令。在 fd 1、2 关闭的复现环境中，前一种命令组写法得到纯粹的 `6`，后一种简单命令写法仍会收进 xtrace。

更完整的防御还包括：

- 生产 hook 不需要逐命令跟踪时，移除 `set -x`；需要时用 `BASH_XTRACEFD` 把 xtrace 指向专用日志 fd。
- hook 入口显式保证 0、1、2 有效，例如统一重定向到 `/dev/null` 或日志文件，避免后续库和 shell 复用标准描述符编号。
- 将外部输入用于 `sed` 前验证格式，例如 `[[ "$new_identity" =~ ^[[:digit:]]+$ ]] || continue`。这不能代替 fd 修复，但能阻止污染值破坏表达式。
- 不要忽略关键配置修改命令的退出状态。原脚本把 `sed` 的 stdout 和 stderr 全部丢弃，又没有检查返回值，使直接错误被伪装成缓存问题。

## 结论

这次故障需要四个条件同时成立：发行版 dhclient 使用带 `O_CLOEXEC` 的标准描述符、daemonize 后再次 `execve()` hook、hook 开启 `set -x`、命令替换运行时 fd 1 和 2 都空缺。命令替换的管道因此占用 1、2，xtrace 与正常 stdout 汇入同一管道，最终污染变量并破坏 `sed` 表达式。

`identity` 从空值变成新编号的缓存逻辑本身没有问题；真正错误发生在“新编号”被赋值的那一刻。
