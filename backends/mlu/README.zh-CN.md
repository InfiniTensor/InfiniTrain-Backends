# 寒武纪 MLU 后端

本后端通过 PrivateUse1 接入 InfiniTrain v0.7.0，目前面向单卡。运行时和 BANG C 内核依赖 Neuware；CNNL 可选，尚未接入 CNCL 多卡通信。

构建时指定 `-DINFINITRAIN_BACKEND=mlu -DUSE_CUDA=OFF -DBUILD_TEST=ON`。构建后运行 `ctest --test-dir build-mlu -L '^mlu$' --output-on-failure` 检查 MLU 公共测试。GPT-2、Llama 3、Mixtral、Qwen 3 的示例共用主框架源码；各模型实测情况、所需数据、运行命令与历史十步结果见[英文指南](README.md)。
