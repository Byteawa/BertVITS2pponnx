# references

放置本地参考音频（声线克隆用），**仅支持 WAV**（PCM 8/16/24/32-bit），例如 3~10 秒清晰单人语音，每段最长 30 秒。

- 该目录下的音频文件已被 `.gitignore` 忽略，仅本说明文件纳入版本管理。WebUI 的「参考音频」下拉框只列出这里的 `.wav` 文件，可逐个添加到参考音频列表并填写每段权重（多段按权重归一化后混合声纹）；也可用本地文件选择框直接上传一段或多段 WAV。
- CLI 可用 `--reference-audio references/a.wav references/b.wav --reference-weights 7 3` 或单段 `--reference-audio references/a.wav` 指定参考音频。
- 新增或删除文件后，在 WebUI 点击「刷新列表」即可看到变化。
- 文件不会上传到任何外部服务，仅在本机解析并提取声纹。
