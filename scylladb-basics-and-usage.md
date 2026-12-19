# ScyllaDB 安装使用与基本原理

## 目录

- [1. 特点概述](#1-特点概述)
- [2. 应用场景](#2-应用场景)
- [3. 安装部署](#3-安装部署)
- [4. 操作使用](#4-操作使用)
- [5. Scylla-manager](#5-scylla-manager)
- [6. 监控](#6-监控)
- [7. 架构](#7-架构)

## 1. 特点概述

一句话概述：Scylla是一个开源、分布式、去中心化、弹性可扩展、高可用、容错、可调一致性、面向行的数据库。

Scylla使用C ++重新实现了Cassandra，以提高性能并利用多核服务。它解决了Apache Cassandra的一些陷阱，是Apache Cassandra的嵌入式替换数据库，这两个数据库之间的驱动程序互相兼容

- 分布式：在多个服务器节点上运行
- 去中心化，没有主从
- 线性扩展：通过添加节点实现水平扩容
- 全球分布：集群可以在地理上分布
- 支持分区容忍度和可用性而不是一致性：最终一致
- 面向行：分区的行数据库，数据存储在稀疏的多维哈希表中，每一行都有一个唯一的键，利用这个键访问这一行的数据
- 写优于读：写入比读取快一个数量级
- 不支持聚合等复杂查询，通过主键支持快速目标读取
- 不支持事务

## 2. 应用场景

- 大规模部署
- 大量写操作
- 多地分布
- 应用演进：由于其支持灵活的数据模式，所以很适合正在演进的应用，能快速部署时跟上应用的变化

与HBase对比

- Scylla是p2p架构，无单点失效问题，Hbase是主从结构，需要选主，维护主从关系
- Scylla是AP系统，也可以通过调整参数使它成为CP系统（只要R+W>N），HBase是CP系统，对数据有强一致性需求的话使用HBase
- Scylla是一个数据存储和数据管理系统。HBase只负责数据管理，它需要配合HDFS和zookeeper来搭建集群
- Scylla写性能好一些，由于数据哈希较分散，读性能不如HBase。HBase写过程比较繁琐，但其数据在region内是排序的，读性能更好
- 两个都适合存放 time-series data，例如传感器数据，网站访问，用户行为，股市交易数据等
- Scylla擅长数据接入（**data ingestion**），因为写性能比较好

## 3. 安装部署

1. 如果安装了自动错误报告工具(abrt)，会与Scylla coredump配置冲突

   ```shell
   sudo yum remove -y abrt
   ```

2. 安装rpm repo

   ```shell
   sudo yum install epel-release
   sudo curl -o /etc/yum.repos.d/scylla.repo -L http://repositories.scylladb.com/scylla/repo/3720ed7b-f9b8-4902-bf9b-4d8a17ea35ce/centos/scylladb-4.4.repo
   ```

3. 安装scylla

   ```shell
   sudo yum install scylla
   #如果安装指定版本
   sudo yum install scylla-3.0.6
   ```

4. 配置scylla

   ```shell
   sudo vim /etc/scylla/scylla.yaml
   ```

   重要参数

   - cluster_name：集群名称，如果部署集群模式，那所有节点的这个名称必须一致
   - seeds：种子节点ip地址，可以是 gossip 找到这些节点加入集群
   - listen_address： 用于连接到集群中其他Scylla节点的IP地址
   - rpc_address：用于客户端连接的接口的IP地址

5. 运行如下脚本，配置操作系统相关设置

   ```shell
   sudo scylla_setup
   ```

6. 启动scylla

   ```shell
   sudo systemctl start scylla-server
   ```

## 4. 操作使用

### Cql

show和desc

```sql
--查看版本
SHOW VERSION
--查看连接的数据库地址
SHOW HOST
--批量执行.cql文件中的命令
SOURCE '/home/thobbs/commands.cql'
--开启和关闭命令追踪
TRACING ON
TRACING OFF

DESCRIBE CLUSTER
DESCRIBE SCHEMA
DESCRIBE KEYSPACES
DESCRIBE KEYSPACE <keyspace name>
DESCRIBE TABLES
DESCRIBE TABLE <table name>
```

keyspace和table

[https://docs.scylladb.com/getting-started/ddl/#truncate-statement](https://docs.scylladb.com/getting-started/ddl/#truncate-statement)

```sql
CREATE KEYSPACE

USE

ALTER KEYSPACE

DROP KEYSPACE

CREATE TABLE

ALTER TABLE

DROP TABLE
```

- `replication`

- `TTL`：[https://docs.scylladb.com/getting-started/time_to_live/](https://docs.scylladb.com/getting-started/time_to_live/)

  INSERT和UPDATE命令为每一个非主键列提供一个TTL值，默认单位是秒

  表级别：在创建时可以设置 default_time_to_live

  默认TTL值是null，表示数据不过期

- 二级索引

  不能以非主键的字段做`where`条件查询，需要在对应的列上创建一个二级索引才可以

数据增删改查

[https://docs.scylladb.com/getting-started/dml/](https://docs.scylladb.com/getting-started/dml/)

```sql
SELECT

INSERT

UPDATE

DELETE

BATCH
```

数据类型

[https://docs.scylladb.com/getting-started/types/](https://docs.scylladb.com/getting-started/types/)

- 数值类型：int、bigint、smallint、tinyint、varint、float、double、decimal
- 文本类型：text、varchar、ascii
- 时间和标识数据：timestamp、date、time、uuid、timeuuid
- 其他数据类型：boolean、blob(二进制大对象)、inet(ip地址)、counter(自增计数器)
- 集合：set、list、map
- 用户自定义类型

### Java

[https://github.com/scylladb/java-driver](https://github.com/scylladb/java-driver)

官方给的这个驱动是有问题的：

1. 驱动版本号书写有问题
2. 修改正确的版本号后，驱动本身的Maven依赖有报错

使用cassandra的java驱动可以实现对于scylla的操作

```xml
<dependency>
    <groupId>com.datastax.oss</groupId>
    <artifactId>java-driver-core</artifactId>
    <version>3.10.2-scylla-1</version>
</dependency>

<dependency>
    <groupId>com.datastax.oss</groupId>
    <artifactId>java-driver-query-builder</artifactId>
    <version>3.10.2-scylla-1</version>
</dependency>

<dependency>
    <groupId>com.datastax.oss</groupId>
    <artifactId>java-driver-mapper-runtime</artifactId>
    <version>3.10.2-scylla-1</version>
</dependency>
```

### Golang

[https://github.com/scylladb/gocql](https://github.com/scylladb/gocql)

```shell
go get github.com/gocql/gocql
```

## 5. Scylla-manager

### 安装

1. 安装scylla-manager-server、scylla-manager-client，最好在非scylla-server集群的节点

   安装

   ```shell
   sudo yum install epel-release
   
   sudo curl -o /etc/yum.repos.d/scylla-manager.repo -L http://downloads.scylladb.com/rpm/centos/scylladb-manager-2.3.repo
   
   sudo yum install scylla-manager-server scylla-manager-client
   ```

   配置

   ```shell
   sudo vim /etc/scylla-manager/scylla-manager.yaml
   ```

   重要参数

   - http：为scylla-manager绑定http访问端口
   - hosts：集群中的节点ip

   启动

   ```shell
   sudo systemctl start scylla-manager.service
   
   sudo systemctl status scylla-manager.service -l
   ```

2. 安装scylla-manager-agent，必须在每个scylla-server的工作节点

   安装

   ```shell
   sudo curl -o /etc/yum.repos.d/scylla-manager.repo -L http://downloads.scylladb.com/rpm/centos/scylladb-manager-2.3.repo
   
   sudo yum install scylla-manager-agent
   
   sudo scyllamgr_agent_setup -y
   ```

   配置

   ```shell
   sudo vim /etc/scylla-manager-agent/scylla-manager-agent.yaml
   ```

   重要参数

   - auth_token：在集群中的任意某个节点使用`scyllamgr_auth_token_gen`命令生成一个token，然后将其配置在每个节点中
   - api_address：复制`/etc/scylla/scylla.yaml`文件中的 api_address。注意api_address参数的父参数是`scylla`

   启动

   ```shell
   sudo systemctl start scylla-manager-agent
   
   sudo systemctl status scylla-manager-agent -l
   ```

3. 加入集群

   从Scylla Manager服务器中，提供节点之一的IP地址，生成的身份验证令牌和自定义名称:

   ```shell
   sctool cluster add --host 34.203.122.52 --name prod-cluster \
   --auth-token "6Es3dm24U72NzAu9ANWmU3C4ALyVZhwwPZZPWtK10eYGHJ24wMoh9SQxRZEluWMc0qDrsWCCshvfhk9uewOimQS2x5yNTYUEoIkO1VpSmTFu5fsFyoDgEkmNrCJpXtfM"
   ```

   通过运行sctool task list命令，验证添加的集群是否具有已注册的修复任务:

   ```shell
   sctool task list
   ```

   通过运行sctool status命令，验证Scylla Manager可以与所有代理通信，并且集群状态为OK:

   ```shell
   sctool status
   ```

### 管理集群

sctool 提供 cluster 和 task 两组子命令，用来管理已经接管的集群

集群管理

```shell
# 查看已接管的集群
sctool cluster list
# 更新集群参数，可以重命名、更换节点、更新认证token
sctool cluster update --cluster <id|name> --name <new-alias>
# 删除集群，该命令没有二次确认，误删后只能重新cluster add
sctool cluster delete --cluster <id|name>
```

集群的 id 和 name 从 cluster list 的输出中获得，之后所有命令都可以用 -c <id|name> 指定目标集群

删除集群后，如果部署了 Scylla-Monitor，还需要把 prometheus/scylla_manager_servers.yml 中对应的 target 一并删除

任务管理

```shell
# 查看集群上的任务
sctool task list --cluster <id|name>
# 手动启动一个任务，task-id 从 task list 的输出中获得
sctool task start repair/<task-id> --cluster <id|name>
# 停止一个任务
sctool task stop repair/<task-id> --cluster <id|name>
# 查看任务的历史执行记录
sctool task history repair/<task-id> --cluster <id|name>
```

2.3 版本新增 suspend 和 resume 命令，用于在维护窗口内暂停和恢复集群上的所有任务

```shell
sctool suspend --cluster <id|name>
sctool resume --cluster <id|name>
```

### 安全检查

将集群添加到Scylla Manager时，Scylla Manager会自动添加三个运行状况检查任务和一个定期修复任务。

运行`sctool task list`命令时，可以看到运行状况检查创建的任务

### 修复

[https://scylladb.github.io/scylla-manager/2.3/repair/index.html](https://scylladb.github.io/scylla-manager/2.3/repair/index.html)

### 数据备份和恢复

[https://scylladb.github.io/scylla-manager/2.3/backup/index.html](https://scylladb.github.io/scylla-manager/2.3/backup/index.html)

[https://scylladb.github.io/scylla-manager/2.3/restore/index.html](https://scylladb.github.io/scylla-manager/2.3/restore/index.html)

## 6. 监控

### Scylla-Monitor

安装

1. 安装docker并添加自身用户到docker用户组，启动docker

   ```shell
   sudo systemctl start docker
   ```

2. 安装Scylla Monitor Stack

   ```shell
   wget https://github.com/scylladb/scylla-monitoring/archive/scylla-monitoring-3.6.3.tar.gz
   
   tar -xvf scylla-monitoring-3.6.3.tar.gz
   
   cd scylla-monitoring-scylla-monitoring-3.6.3
   ```

3. 配置

   创建`prometheus/scylla_servers.yml`文件

   ```yaml
   - targets:
          - 192.168.138.130:9180
          - 192.168.138.131:9180
          - 192.168.138.132:9180
     labels:
          cluster: Scylla_Test_Cluster
          dc: datacenter1
   ```

4. 运行

   ```shell
   ./start-all.sh -s prometheus/scylla_servers.yml -d prometheus_data
   ```

5. 访问grafana，[http://192.168.138.129:3000](http://192.168.138.129:3000)

### nodetool

```shell
nodetool status
```

### 增删节点

添加节点

1. 在新节点上安装 scylla，版本必须与集群现有节点一致，并按安装部署一节的步骤完成 scylla.yaml 配置，其中 cluster_name 与集群一致，seeds 指向集群中现有节点的IP，listen_address 和 rpc_address 为新节点IP

2. 启动节点

   ```shell
   sudo systemctl start scylla-server
   ```

   启动后节点自动 bootstrap，集群中的其他节点会把属于它的数据流过来，耗时取决于数据量和带宽

3. 用 nodetool status 确认，新节点先显示 UJ（Up Joining，正在接收数据），接收完成后变为 UN（Up Normal）

4. 新节点 UN 后，在其他每个节点上执行 cleanup，清理已经迁移出去、不再属于该节点的数据

   ```shell
   nodetool cleanup
   ```

删除节点

- 节点还在运行时，在该节点本机执行 decommission，节点会把数据流给剩余节点后退出集群。执行前确认剩余节点磁盘空间足够容纳流入的数据，用 nodetool netstats 可以观察数据流出的进度

  ```shell
  nodetool decommission
  ```

- 节点已经死亡且无法恢复时，在其他任意一个存活节点上执行 removenode，Host ID 从 nodetool status 的输出中获得。前提是其余节点全部处于 UN 状态，执行前先做一次全集群 repair 保证副本数据最新

  ```shell
  nodetool removenode <Host ID>
  ```

替换死亡节点

- 在新节点上安装相同版本的 scylla，配置 scylla.yaml 时额外加一行 replace_node_first_boot，值为死亡节点的 Host ID。新节点启动后直接接管死亡节点的令牌区间，集群其他节点把数据流过来，死亡节点自动被移出环，无需再执行 removenode

  ```yaml
  # /etc/scylla/scylla.yaml
  replace_node_first_boot: 675ed9f4-6564-6dbd-ca08-43fddce952de
  ```

## 7. 架构

### 数据中心和机架

![图片来源自《Cassandra权威指南》](image/datacenter-and-racks.jpeg)

数据中心(data center)是机架的一个逻辑集合。

Cassandra会充分利用用户提供的集群拓扑的有关信息来确定在哪里存储数据，以及如何高效地路由查询。会尝试将数据的副本存储在多个数据中心，从而尽可能提高可用性和分区和容错性，同时尽量将查询路由到本地数据中心的节点上来得到最优的性能。

### 去中心化

为了去中心化和数据容错，Cassandra使用了gossip协议，允许每个节点跟踪集群中其他节点的状态信息。

Cassandra使用Gossiper类管理本地节点的Gossip，其会维护存活和死亡节点的一个列表。具体工作如下：

1. 每隔一秒，Gossiper会在集群中选择一个随机的节点，并初始化与它的一个Gossip会话。每轮Gossip需要3个消息
2. Gossip发起者向它选择的一个朋友发送一个`GossipDigestSynMessage`
3. 这个朋友收到这个消息时，会返回一个`GossipDigestAckMessage`
4. 发起者从朋友那里收到这个ack消息时，会向朋友发送一个`GossipDigesAck2Message`结束这轮Gossip

Gossiper判断另一个端点已经死亡时，会将这个端点“判为死亡”，即在本地列表中标志其为死亡，并记入日志。

### 数据分布

![图片来源自《Cassandra权威指南》](image/data-distribution.jpeg)

Cassandra将一个集群管理的数据表示为环。会为环中的每个节点分配一个或多个数据区间或范围，由一个令牌描述，这个会确定数据在环中的位置。

令牌是用来标识各个分区的一个64位整数ID，因此可以得出令牌的范围-2^63 ~ 2^63-1。

一个节点拥有小于或等于该节点令牌并且大于前一个节点令牌的值区间，有最小令牌的节点拥有小于或等于其令牌区间以及大于最大令牌的区间，这也称为 “回绕区间”，这样令牌就可以指定一个完整的环。

设计这种结构是为了能够将连续的令牌区间分散分布到不同机架的节点上。

分区器(Partitioner)会使用一个哈希函数将数据分配到节点，这个哈希函数将为分区键计算一个令牌。这个分区键令牌会与不同节点的令牌值比较来得到其区间，确定拥有这个数据的节点

### 复制策略

节点要作为不同数据区间的一个副本，如果一个节点宕机，其他副本仍能响应对这个数据区间的查询，Cassandra采用了一种对用户透明的方式将数据复制到节点，副本因子就是集群中将接收相同数据副本的节点个数。

为了确定副本的放置，提供了两种复制实现策略：

- SimpleStrategy：从分区器指示的节点开始，将副本放置在环中连续的节点上
- NetworkTopologyStrategy：允许为每个数据中心指定一个不同的副本因子。在一个数据中心，会适当地将副本分配到不同机架来得到最大可用性

### 一致性级别

对于读操作，一致性级别指定了返回数据之前必须有多少个副本节点响应一个读查询。读一致性取最新的数据。

对于写操作，一致性级别指定必须有多少个副本节点响应这个写操作，才能向客户报告这是一个成功的写操作。

一致性是可调的，一致性级别有如下几个：

- ONE
- TWO
- THREE
- QUORUM：大多数副本(副本因子/2+1)
- ALL：所有副本

区分强弱一致性的公式：R + W > N = 强一致性

- R：读副本数
- W：写副本数
- N：副本因子

### 读写流程

memtable、SSTable、Commit log

- 写：所有的写操作都是顺序的，就是所有写操作都是追加操作
  1. 记录数据到 Commit log。
  2. 写数据到 memtable，每个memtable包含一个特定的表的数据。
  3. memtable达到一个阈值时，数据flush到磁盘上一个名为SSTable的文件中
- 删：不会立即真正删除数据，先标记后合并策略
