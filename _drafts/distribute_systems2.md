---
layout: post
title: 分布式系统概述
tags: ["distributed systems", "distribute algorithms"]
date:
update:
---

Andrew S. Tanenbaum, Maarten van Steen, distributed systems: principles and paradigms

6 7 8章的主题：
- 同步
- 一致性与复制
- 容错

这个章节的组织非常有启发性：
分布式系统的核心问题是没有上帝视角，每个进程的知识都不是完全的。

一致性和复制分布式系统要达成的目标；同步和容错都是问题+手段：
同步解决的是多个进程对事件发生的顺序达成共识。机制可能是ntp、lamport时钟、互斥锁；
容错为了面对知识不完全的另一个具体表现：进程崩溃或撒谎、分区；

系统模型的一个核心内容就是建模出来进程的知识是如何不完全的，系统能提供哪些能力，受哪些限制。
基于**系统模型**和**具体问题（达成的目标）**，就有了各种分布式算法；这两者都能反应实际的物理环境时，这个算法就有实际作用了。
