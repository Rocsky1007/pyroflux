例1：启动默认配置的 gpu worker，并立刻运行 python3 benchmark.py
> mlx worker launch -- python3 benchmark.py (默认分配一块 v100-32g卡) 或 run -- python3 benchmark.py


例2：使用默认配置创建 worker 容器，并登录该容器：
> mlx worker launch --  bash


例3: 带参数配置创 建worker 容器，并执行 shell 脚本：
> mlx worker launch --cpu=4 --memory=10 --gpu 1 --type v100-32g-half  -- bash script.sh


例4: 纯 cpu 跑shell 脚本，不需要 gpu：
> mlx worker launch --cpu=4 --memory=10 --gpu 0  -- bash script.sh

例5：多卡训练
> mlx worker launch --gpu 2 --memory 40 -- horovodrun -np 2 python3 hvd_benchmark.py --batch-size 128

> mlx worker launch --cpu 20 --memory 80 --gpu 2 -- python3 tf.py --use_synthetic_data --num_gpus 2


