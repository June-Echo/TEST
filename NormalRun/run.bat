@echo off

python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "roseagg" --attack_mode "NEUROTOXIN" --number_of_adversaries 3 || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "flame" --attack_mode "NEUROTOXIN" --number_of_adversaries 3 || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "fltrust" --attack_mode "NEUROTOXIN" --number_of_adversaries 3 || echo Error ignored
@REM python trainer.py：调用 Python 解释器执行 trainer.py 脚本。

@REM --dataset "fmnist"：指定使用的数据集为 Fashion MNIST（fmnist）
@REM --params "utils/fmnist_params.yaml"：指定使用 utils/fmnist_params.yaml 文件中的参数配置
@REM --aggregation_rule "roseagg"：指定使用 roseagg 作为联邦学习的聚合规则
@REM --attack_mode "NEUROTOXIN"：指定攻击模式为 NEUROTOXIN
@REM --number_of_adversaries 3：指定恶意客户端的数量为 3
@REM || echo Error ignored：|| 是逻辑或运算符，表示如果前面的 python 命令执行失败（返回非零退出码），则执行 echo Error ignored 命令，打印 Error ignored 信息


python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "avg" --attack_mode "MR" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "flame" --attack_mode "MR" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "fltrust" --attack_mode "MR" || echo Error ignored

python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "avg" --attack_mode "EDGE_CASE" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "flame" --attack_mode "EDGE_CASE" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "fltrust" --attack_mode "EDGE_CASE" || echo Error ignored

@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "flame" --attack_mode "NEUROTOXIN" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "fltrust" --attack_mode "NEUROTOXIN" || echo Error ignored

@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "avg" --attack_mode "MR" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "flame" --attack_mode "MR" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "fltrust" --attack_mode "MR" || echo Error ignored


@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "secfft" --attack_mode "EDGE_CASE" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "secfft" --attack_mode "NEUROTOXIN" || echo Error ignored
@REM python trainer.py --dataset "fmnist" --params "utils/fmnist_params.yaml" --aggregation_rule "secfft" --attack_mode "MR" || echo Error ignored



echo All commands executed.
pause



