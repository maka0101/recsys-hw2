# ДЗ 2. данные и запуск

Расанов Макар

[архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0) весит 763 МБ, с распаковкой и кешем нужно около 2 ГБ. брал все 104 503 статьи и 75 910 пользователей

### локально

```bash
cd hw2
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

дальше открыть `experiments.ipynb` из `hw2`, выбрать ядро из `.venv` и нажать Run All

данные скачаются в первой ячейке. если Dropbox вернёт ошибку, скачать архив по ссылке выше и положить в `hw2/data/zen_dataset.tar.gz`, распаковывать не нужно

### Kaggle

из `hw2` запустить `python kaggle_notebook.py`, он соберёт `kaggle.ipynb` вместе с кодом из `models/`

импортировать его через File → Import Notebook, подключить архив как приватный Dataset через Add Input и включить Internet для установки `sparse-dot-topn`. дальше Save Version → Save & Run All

у меня на Kaggle CPU прогон занял 13 минут 36 секунд без загрузки архива
