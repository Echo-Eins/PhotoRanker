"""Recognize Anything (RAM) с LoRA DAPE — только для сборки (tools/export_osediff.py): из
исходных весов собирается трассированный TorchScript тегера, приложение этого кода не требует.

Перенесено из https://github.com/cswry/OSEDiff (папка ram, коммит
cdd3b7b04850fa9bb7faf8f2187edd279cc96507; лицензия репозитория — Apache-2.0), в свою очередь
из Recognize Anything (https://github.com/xinyu1205/recognize-anything, Apache-2.0) и SeeSR
(DAPE, https://github.com/cswry/SeeSR). Правки: импорты под transformers 4.57 (ModelOutput,
pytorch_utils) и без скачивания по сети; токенизатор BERT — из каталога BERT_PATH; убраны
ViT-ветки, которые тегеру Swin-L не нужны.
"""
