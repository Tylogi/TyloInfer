# 桌面端打包

在仓库根目录运行 `make package studio` 或 `make package agent`。这两个命令调用 `packaging/build.mjs`，在当前平台生成对应的 Electron 安装包。

平台依赖、签名和产物目录见[桌面打包指南](guide/build.md#desktop-packaging)。
