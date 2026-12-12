# История экспериментов

Здесь собраны этапы разработки, команды и результаты по отдельным выборкам. Итоговый контроль и запуск приложения описаны в основном README.

### Покрытие городов по ячейкам

Данные покрытия хранятся в `data/dataset/city_coverage_v1`. План использует сетку UTM 1×1 км в границах каждого города и подбирает до 15 кадров в ячейке, отдавая предпочтение разным сериям и точкам съёмки. Целые серии из валидационной и тестовой частей зарезервированы.

```powershell
.\.venv\Scripts\python.exe -m evaluation.city_coverage plan
.\.venv\Scripts\python.exe -m evaluation.city_coverage download
.\.venv\Scripts\python.exe -m evaluation.city_coverage_features
.\.venv\Scripts\python.exe -m evaluation.test_city_coverage build
.\.venv\Scripts\python.exe -m evaluation.test_city_coverage test
.\.venv\Scripts\python.exe -m evaluation.plot_city_coverage
```

Модуль `evaluation.refresh_city_coverage` запрашивает актуальные тайлы Mapillary для ячеек с недостатком снимков. После обновления каталога команда `plan` пересчитывает остаток загрузок. В `output/city_coverage` сохраняются карта, счётчики по ячейкам и две оценки точности. В первом тесте допускаются кадры других серий из тех же районов. Во втором все тестовые пространственные блоки исключаются из расширенного индекса.

Приложение использует проверенный `data/dataset/city_coverage_v1/dense_index.npz` для оценки координат и подбора похожих кадров. Классификатор города загружается из `data/dataset/expansion_v2/belarus_v2.npz`.

### Дообучение дескриптора

Обучаемая проекция использует признаки DINOv2 + VLAD. Положительные пары берутся из разных серий в радиусе 240 м, а трудные отрицательные примеры выбираются среди визуально похожих кадров на расстоянии от 650 м. OpenCV проверяет кандидатов по локальным признакам SIFT. Весь набор для дообучения берётся из плотного индекса.

```powershell
.\.venv\Scripts\python.exe -m evaluation.finetune_belarus
.\.venv\Scripts\python.exe -m evaluation.build_belarus_geometry
.\.venv\Scripts\python.exe -m evaluation.build_belarus_words
.\.venv\Scripts\python.exe -m evaluation.benchmark_finetuning calibrate
.\.venv\Scripts\python.exe -m evaluation.benchmark_finetuning test
.\.venv\Scripts\python.exe -m evaluation.plot_belarus_finetuning
```

Выбор контрольной точки, долей признаков и порога геометрической проверки выполняется на валидационной выборке. В `output/belarus_finetuning` сохраняются метрики, результаты по кадрам и сравнение вклада нейросетевого дескриптора и геометрии.

При наличии `learned_index.npz` и `local_words.npz` в `data/dataset/belarus_finetuning_v1` приложение использует дообученный дескриптор и геометрическую проверку кандидатов.

Независимая проверка хранится в `data/dataset/fresh_belarus_test_v1/sample.csv`. Она содержит по одному снимку из каждой новой серии. Сбор плотного индекса и дообучение исключают эти серии. Скрипт `evaluation.benchmark_fresh_belarus` сравнивает текущие веса с прежним плотным индексом и сохраняет прогнозы и разбор ошибок в `output/belarus_fresh_test`.

### Переранжирование кандидатов

Модель оценивает сходство признаков DINOv2 + VLAD, геометрическое совпадение SIFT и согласие разных серий вблизи точки. Для каждого обучающего запроса вся его серия исключается из списка кандидатов. Параметры выбираются на валидации, а итог сравнивается с прежним результатом на тех же 600 тестовых снимках.

```powershell
.\.venv\Scripts\python.exe -m evaluation.belarus_rerank_evidence train
.\.venv\Scripts\python.exe -m evaluation.belarus_rerank_evidence val
.\.venv\Scripts\python.exe -m evaluation.train_belarus_reranker fit
.\.venv\Scripts\python.exe -m evaluation.belarus_rerank_evidence test
.\.venv\Scripts\python.exe -m evaluation.train_belarus_reranker test
.\.venv\Scripts\python.exe -m evaluation.plot_belarus_reranker
```

Подготовка признаков использует локальные данные и сохраняет результат для каждого снимка, поэтому её можно возобновить после остановки. Отчёт в `output/belarus_reranker` включает координаты и ошибку для каждого снимка, общие метрики и графики по городам.

Вариант с корректировкой исходной точки обучается командами `evaluation.train_belarus_reranker gain-fit` и `evaluation.train_belarus_reranker gain-test`. Команда `evaluation.plot_belarus_reranker --gain` сохраняет его графики в `output/belarus_reranker_gain`. Этот вариант сохраняет точку с подтверждённым геометрическим совпадением и применяет сдвиг, когда ожидаемый выигрыш превышает порог, выбранный на валидации.

Команда `evaluation.plot_belarus_reranker --compare` строит сводный график `output/belarus_reranker/comparison.png` по обоим отчётам. На 600 контрольных снимках текущая модель получила 201 попадание в пределах 1 км, переранжирование получило 198, а корректировка точки получила 201. В приложении используется текущая модель.

### Пространственное дообучение дескриптора

Дескриптор дообучается на сохранённых признаках DINOv2 + VLAD. В обучении участвуют пары из разных серий, визуально похожие кадры других мест и вероятностные метки соседних участков. В каждом батче случайно отключается часть кластеров VLAD. Геометрически подтверждённые результаты прежней модели используются при сравнении обеих версий.

```powershell
.\.venv\Scripts\python.exe -m evaluation.train_spatial_belarus
.\.venv\Scripts\python.exe -m evaluation.train_spatial_belarus --calibrate
.\.venv\Scripts\python.exe -m evaluation.benchmark_spatial_belarus
.\.venv\Scripts\python.exe -m evaluation.plot_spatial_belarus
```

Контрольная точка и параметры подбираются на 294 валидационных кадрах. Сравнение на 600 снимках и координаты для каждого результата сохраняются в `output/belarus_spatial_training`. Веса сохраняются отдельно в `data/dataset/belarus_spatial_v1`.

`evaluation.train_patch_belarus` проверяет обучаемое преобразование отдельных токенов DINOv2 перед агрегацией VLAD. Для этой проверки обе версии используют один каталог из кадров с сохранёнными локальными токенами. Результат сохраняется в `output/belarus_spatial_training/patch_validation.json`.

Вариант `evaluation.train_patch_belarus --query-only` обучает адаптер входных кадров для поиска по полному каталогу. Команды `evaluation.benchmark_spatial_belarus --patch` и `evaluation.plot_spatial_belarus --patch` оценивают выбранный адаптер на тех же 600 снимках. Токены контрольных кадров вычисляются локально и сохраняются для повторных прогонов.

### Геометрически подтверждённые пары

Близкие фотографии из разных серий проходят геометрическую проверку SIFT. Сохранённые пары используются для обучения проекции дескриптора и весов кластеров VLAD. Поиск дополнительных ракурсов проверяется отдельно. Все параметры подбираются на валидации до сравнения на 600 контрольных кадрах.

```powershell
.\.venv\Scripts\python.exe -m evaluation.mine_geometric_pairs
.\.venv\Scripts\python.exe -m evaluation.train_verified_belarus fit
.\.venv\Scripts\python.exe -m evaluation.train_verified_belarus test
.\.venv\Scripts\python.exe -m evaluation.train_verified_belarus fit-channels
.\.venv\Scripts\python.exe -m evaluation.train_verified_belarus test-channels
.\.venv\Scripts\python.exe -m evaluation.benchmark_scene_consensus cache-val
.\.venv\Scripts\python.exe -m evaluation.benchmark_scene_consensus fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_scene_consensus cache-test
.\.venv\Scripts\python.exe -m evaluation.benchmark_scene_consensus test
```

EigenPlaces добавляет второй визуальный дескриптор. Для его варианта с дообучением веса признаков подбираются по подтверждённым парам Минска и Гродно. Исходные веса ResNet18-512 берутся из [официального релиза EigenPlaces](https://github.com/gmberton/EigenPlaces/releases/tag/v1.0) и хранятся в `data/dataset/belarus_geometry_training_v1/ResNet18_512_eigenplaces.pth`. Кодирование выполняется локально и сохраняется по пакетам.

```powershell
.\.venv\Scripts\python.exe -m evaluation.encode_eigenplaces_belarus gallery val test
.\.venv\Scripts\python.exe -m evaluation.benchmark_eigenplaces_belarus fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_eigenplaces_belarus test
.\.venv\Scripts\python.exe -m evaluation.plot_verified_belarus
```

Метрики, координаты по каждому снимку и график сохраняются в `output/belarus_geometry_training`.

### Сбор повторных проездов

План отдаёт приоритет сериям в Гродно и участкам Минска с недостатком подтверждённых совпадений. При подборе учитываются ошибки поиска на обучающих кадрах с исключением их серии, расстояние и направление камеры. Валидационные и контрольные серии исключаются. Скачанные кадры, их дескрипторы и подтверждённые пары хранятся в `data/dataset/belarus_repeat_drives_v1` отдельно от исходного каталога.

```powershell
.\.venv\Scripts\python.exe -m evaluation.repeat_drives plan
.\.venv\Scripts\python.exe -m evaluation.repeat_drives download
.\.venv\Scripts\python.exe -m evaluation.build_repeat_drives encode
.\.venv\Scripts\python.exe -m evaluation.build_repeat_drives geometry
.\.venv\Scripts\python.exe -m evaluation.train_repeat_drives gallery
.\.venv\Scripts\python.exe -m evaluation.train_repeat_drives fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_repeat_drives cache-val
.\.venv\Scripts\python.exe -m evaluation.benchmark_repeat_drives fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_repeat_drives cache-test
.\.venv\Scripts\python.exe -m evaluation.benchmark_repeat_drives test
.\.venv\Scripts\python.exe -m evaluation.check_repeat_drives_holdout
.\.venv\Scripts\python.exe -m evaluation.plot_repeat_drives
```

Скачивание использует `MAPILLARY_ACCESS_TOKEN` из окружения или `.env`. Вычисление дескрипторов поддерживает сохранённый OpenVINO и PyTorch. Вторая проверка использует 236 кадров из пространственного теста и ту же выбранную конфигурацию дообучения. Метрики, карта повторных проездов и координаты по каждому контрольному кадру сохраняются в `output/belarus_repeat_drives`.

### Продолжение после 32-й эпохи

Две ветки начинают с одного сохранённого дескриптора эпохи 32. Первая использует 7 046 прежних кадров, вторая включает 3 099 кадров повторных проездов. Обе получают одинаковое число обновлений в эпохе. Начальный архив содержит веса, поэтому оптимизатор запускается заново с последней скоростью оригинального обучения. Новые чекпойнты также сохраняют состояние оптимизатора и расписания.

```powershell
.\.venv\Scripts\python.exe -m evaluation.continue_belarus same --end 48
.\.venv\Scripts\python.exe -m evaluation.continue_belarus expanded --end 48
.\.venv\Scripts\python.exe -m evaluation.benchmark_continuation fit --max-epoch 48
.\.venv\Scripts\python.exe -m evaluation.benchmark_continuation test
.\.venv\Scripts\python.exe -m evaluation.check_continuation_holdout
.\.venv\Scripts\python.exe -m evaluation.plot_continuation
```

Отчёт в `output/belarus_continuation` сверяет старые этапы по одному набору из 236 фотографий. Для продолжения параметры выбираются на 294 валидационных кадрах. Контроль на 600 кадрах сравнивает выбранный чекпойнт с действующей моделью и весами эпохи 32 на том же каталоге. Выбранная конфигурация также проверяется на исходных 236 контрольных фотографиях.

### Заполнение пробелов в покрытии улиц

Сбор выбирает кадры в слабо покрытых участках размером 125×125 м. Сначала распределяет кадры по улицам, затем добавляет независимый проезд рядом с уже выбранной точкой для проверки совпадения сцены. Исключаются ранее загруженные изображения и контрольные серии. Новые фотографии и веса хранятся отдельно в `data/dataset/belarus_street_gaps_v1`.

```powershell
.\.venv\Scripts\python.exe -m evaluation.street_gaps plan
.\.venv\Scripts\python.exe -m evaluation.street_gaps download
.\.venv\Scripts\python.exe -m evaluation.train_street_gaps encode
.\.venv\Scripts\python.exe -m evaluation.train_street_gaps geometry
.\.venv\Scripts\python.exe -m evaluation.train_street_gaps gallery
.\.venv\Scripts\python.exe -m evaluation.train_street_gaps fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_street_gaps cache-val
.\.venv\Scripts\python.exe -m evaluation.benchmark_street_gaps fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_street_gaps cache-test
.\.venv\Scripts\python.exe -m evaluation.benchmark_street_gaps test
.\.venv\Scripts\python.exe -m evaluation.plot_street_gaps
```

Сравниваются прежний результат эпохи 40, те же веса с новым покрытием и лучший вариант на валидации после проверки двух дополнительных чекпойнтов. Координаты, покрытие, карта и график сохраняются в `output/belarus_street_gaps`.

### Проверка длительности обучения до 120-й эпохи

Этот запуск берёт веса эпохи 40 и выполняет 80 дополнительных эпох на существующем каталоге. Чекпойнты и состояние оптимизатора хранятся отдельно. На валидации сравниваются одинаковая конфигурация поиска для всех чекпойнтов и вариант с подобранным весом дескриптора. Среди первых 20 кандидатов учитывается один кадр на серию съёмки в предсказанном городе. Итоговый тест сравнивает исходные веса, предыдущий короткий цикл, выбранные веса и эпоху 120.

```powershell
.\.venv\Scripts\python.exe -m evaluation.train_street_gaps fit-long
.\.venv\Scripts\python.exe -m evaluation.benchmark_long_training fit
.\.venv\Scripts\python.exe -m evaluation.benchmark_long_training test
.\.venv\Scripts\python.exe -m evaluation.plot_long_training
```

Метрики по эпохам, таблица по фотографиям и график сохраняются в `output/belarus_long_training`.

### Сопоставление локальных фрагментов DINOv2

Для каждого запроса сопоставляются фрагменты DINOv2 в первых 20 кадрах из разных серий. Взаимные соответствия проходят геометрическую проверку. Точка обновляется, когда совпадения подтверждают несколько серий рядом и конкурирующий участок явно уступает. Пороги настраиваются на 294 валидационных кадрах. Сравнение с исходным поиском эпохи 120 проводится на тех же 600 контрольных снимках.

```powershell
.\.venv\Scripts\python.exe -m evaluation.patch_consensus_belarus prepare
.\.venv\Scripts\python.exe -m evaluation.patch_consensus_belarus encode
.\.venv\Scripts\python.exe -m evaluation.patch_consensus_belarus match
.\.venv\Scripts\python.exe -m evaluation.patch_consensus_belarus fit
.\.venv\Scripts\python.exe -m evaluation.patch_consensus_belarus test
.\.venv\Scripts\python.exe -m evaluation.plot_patch_consensus
```

Токены и геометрические совпадения сохраняются в `data/dataset/belarus_patch_consensus_v1`. Метрики и график записываются в `output/belarus_patch_consensus`.

### Обучение ранжирования кандидатов эпохи 120

Для каждого обучающего фото из локального каталога исключаются все кадры из его серии. Ранжировщик сравнивает исходный прогноз с эталонами из 20 разных серий в каждом городе. GPS задаёт целевой порядок при обучении. При поиске модель получает визуальные сходства, оценку города и поддержку эталонов рядом с кандидатом. Пороги смены точки и города выбираются на валидации. Контрольные 600 фото используются для сравнения с воспроизведёнными прогнозами эпохи 120.

```powershell
.\.venv\Scripts\python.exe -m evaluation.train_belarus_pair_ranker prepare-train
.\.venv\Scripts\python.exe -m evaluation.train_belarus_pair_ranker prepare-val
.\.venv\Scripts\python.exe -m evaluation.train_belarus_pair_ranker fit
.\.venv\Scripts\python.exe -m evaluation.train_belarus_pair_ranker prepare-test
.\.venv\Scripts\python.exe -m evaluation.train_belarus_pair_ranker test
.\.venv\Scripts\python.exe -m evaluation.plot_belarus_pair_ranker
```

Веса кандидата хранятся в `data/dataset/belarus_pair_ranker_v1`. График, метрики и ошибки по каждому контрольному фото сохраняются в `output/belarus_pair_ranker`.

### Совместный поиск DINOv2 и EigenPlaces

В автоматическом режиме DINOv2 и EigenPlaces оценивают участки карты каждый по своим визуальным признакам. Вес кадров, похожих на многие несвязанные фотографии, уменьшается. В каждом поиске одна серия съёмки даёт один голос. Подтверждённые геометрией совпадения сохраняются. На 600 контрольных снимках совместный поиск дал 249 попаданий в радиусе 1 км вместо 237 у эпохи 120. Медианная ошибка снизилась с 2,09 до 1,89 км.

Поле «Город, если известен» ограничивает локальный поиск выбранным городом, включая геометрическую проверку. В этом режиме используется локальная дообученная модель с явно заданным городом. Режим «Весь мир» использует StreetCLIP.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_belarus_spatial_fusion build fit test package
.\.venv\Scripts\python.exe -m evaluation.plot_belarus_spatial_fusion
.\.venv\Scripts\python.exe -m evaluation.benchmark_belarus_city_hint
```

Отчёты сохраняются в `output/belarus_spatial_fusion` и `output/belarus_city_hint`. Приложение загружает проверенный пакет `data/dataset/belarus_spatial_fusion_v1/release.npz`. Чтобы запустить предыдущую автоматическую модель, установите `$env:GEOLOCATE_SPATIAL_FUSION = '0'` перед запуском Streamlit.

Ограничение на сдвиг применяется к приблизительным точкам. Если эталонный кадр прошёл геометрическую проверку, приложение сохраняет его координаты даже при большом расхождении с предварительной оценкой. Сравнение на контрольных снимках сохраняется в `output/belarus_geometry_cap`. Для воспроизведения прежнего поведения установите `$env:GEOLOCATE_PRESERVE_GEOMETRY = '0'`.

После проверки эталонов из расширенного каталога приложение учитывает и ранние совпадения, и новых геометрически сильных конкурентов. Если совокупных свидетельств недостаточно для выбора одной точки, приложение возвращает приблизительную оценку. Сравнение на 80 новых сериях доступно в `output/belarus_extended_words/fresh_revision.json`. Для воспроизведения прежнего поведения установите `$env:GEOLOCATE_REQUIRE_GEOMETRY_AGREEMENT = '0'`.

Экспериментальный отбор по участкам улиц сохраняет несколько кандидатов из длинной серии, если кадры относятся к разным участкам. На 80 новых сериях из отчёта `output/belarus_spatial_cells/fresh.json` медиана и число попаданий в пределах 1 км совпали с обычным поиском. Вариант доступен для воспроизведения сравнения через `$env:GEOLOCATE_MINSK_SPATIAL_CELLS = '1'`.

Обученный ранжировщик районов Минска сравнивает исходную точку с альтернативами по оценкам DINOv2 + VLAD, SALAD, расширенной галереи и геометрической проверке. Для воспроизведения обучения запустите `python -m evaluation.train_belarus_minsk_reranker`, а для проверки на отдельных сериях — `python -m evaluation.check_belarus_minsk_reranker`. Отчёты и график сохраняются в `output/belarus_minsk_reranker`. Эксперимент можно включить через `$env:GEOLOCATE_MINSK_RERANK = '1'`.

Эксперимент с геометрией альтернативных зон даёт каждой независимой серии один голос внутри участка. На повторной проверке 80 отдельных серий основная точка или одна из прежних зон попадала в радиус 1 км в 45 случаях. После добавления геометрических зон число осталось тем же. Вариант доступен через `$env:GEOLOCATE_GEOMETRY_AREAS = '1'`. Отчёты и график находятся в `output/belarus_geometry_areas`.

Поиск по фрагментам сравнивает девять перекрывающихся областей DINOv2 с индексом всей локальной галереи. Соседние совпадения группируются, каждая серия съёмки даёт один голос внутри группы. Вариант `$env:GEOLOCATE_FRAGMENT_SEARCH = '1'` добавляет до двух зон к существующему списку и показывает эталонный кадр для каждой. Индекс воспроизводится командой `python -m evaluation.build_belarus_fragment_search`. Отчёты находятся в `output/belarus_fragment_search`.

Эксперимент `$env:GEOLOCATE_DUAL_CITY = '1'` сопоставляет пространственно согласованные группы совпадений Минска и Гродно перед выводом приблизительных координат. На 80 независимых сериях прежний и новый режимы дали медиану 1 201 м, 36 попаданий в пределах 1 км и 10 ошибок свыше 200 км. Параметры подбираются командой `python -m evaluation.train_belarus_dual_city`, парная проверка запускается через `python -m evaluation.check_belarus_dual_city`. Отчёты и графики находятся в `output/belarus_dual_city`.

Перед подтверждением геометрического совпадения приложение повторно проверяет эталон, исключив нижние 6% обоих кадров. Это ограничивает влияние одинаковых надписей видеорегистратора. На проблемном снимке ошибка снизилась с 245,7 до 3,1 км. Для сравнения с прежней проверкой задайте `$env:GEOLOCATE_CLEAN_GEOMETRY = '0'`. Результаты повторного прогона и проверки на отдельных сериях сохраняются командой `python -m evaluation.check_belarus_clean_geometry` с параметром `--independent` для второго прогона.

Финальная проверка использует 80 новых серий, по 40 из каждого города и одному снимку на прогноз. Симметричная геометрическая проверка эталонов двух городов не изменила медиану 2 170 м, 29 попаданий в пределах 1 км и 11 ошибок свыше 200 км. Она оставлена отключённой по умолчанию. Сравнение, результаты по кадрам и проверки запуска находятся в `output/belarus_release_check`. Повторный запуск доступен через `python -m evaluation.check_belarus_release`.

### Сравнение по целевой медиане 1 км

Первый эксперимент объединяет признаки полного снимка и трёх его областей. Второй сравнивает исходный дескриптор SALAD с вариантом, адаптированным на геометрически подтверждённых парах из каталога Беларуси. Оценка использует те же 600 контрольных фото и GPS каждого кадра. Порог смены точки выбирается на 294 валидационных фото.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_belarus_multiview encode collect fit test
$env:GEOLOCATE_SALAD_CACHE = 'D:/GeoLocator_SALAD_Cache'
.\.venv\Scripts\python.exe -m evaluation.encode_belarus_salad val test gallery
.\.venv\Scripts\python.exe -m evaluation.benchmark_belarus_salad build fit geometry test
.\.venv\Scripts\python.exe -m evaluation.rank_belarus_salad
.\.venv\Scripts\python.exe -m evaluation.plot_belarus_one_kilometer
```

Кэш SALAD содержит пакетные дескрипторы и `dino_salad.ckpt` из [официального релиза](https://github.com/serizba/salad/releases/tag/v1.0.0). Вычисление возобновляется с первого отсутствующего пакета. График сравнения сохраняется в `output/belarus_one_kilometer/comparison.png`.

### Поиск по нескольким странам и уточнение по SALAD

Основной текстовый ответ StreetCLIP формируется каскадом «страна → город». Дополнительный поиск по городам трёх наиболее вероятных стран предлагает до двух альтернатив. Он включает крупнейший город для стран без населённых пунктов от 100 тысяч жителей в WorldCities. При наличии локального архива StreetCLIP проверяет 16 визуально ближайших эталонов из разных серий. Подтверждённое по SIFT совпадение даёт координаты по эталонным снимкам. Когда такого совпадения нет, карта показывает центр города из основного ответа. Регион берётся из WorldCities.

В автоматическом поиске по Минску и Гродно дополнительный дескриптор SALAD уточняет неподтверждённые точки после DINOv2 и EigenPlaces. Используются параметры из `config/belarus_salad.json`, существующая модель и каталог дескрипторов. Расположение кэша можно задать переменной `GEOLOCATE_SALAD_CACHE`; приложение также проверяет `data/dataset/belarus_salad_v1` и `D:/GeoLocator_SALAD_Cache`. Отключение уточнения: `$env:GEOLOCATE_SALAD = '0'`. При заданном пользователем городе сохраняется поиск с ограничением по городу.

Сравнение глобальных алгоритмов запускается командами `python -m evaluation.compare_global_search international` (24 фотографии известных объектов, две серии по 12) и `python -m evaluation.compare_global_search belarus` (236 уличных кадров, поиск по всему миру). Изображения первой группы и ссылки на их источники находятся в `data/dataset/global_examples_v1`; для воспроизведения подборки доступна команда `python -m evaluation.global_examples`.

### Проверка реальных сцен

Международная проверка сравнивает точность страны, административного региона, города и попадание города в первые три ответа. Она включает отобранные вручную уличные снимки Commons, архив известных ориентиров и белорусские кадры Mapillary из отдельных серий. Список отобранных Commons-файлов с атрибуцией хранится в `data/dataset/global_course_v1/reviewed.json`. Отчёт проверяет наличие города в каталоге и отдельно фиксирует тест с подставленными EXIF-координатами при неизменных пикселях.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_global_course
.\.venv\Scripts\python.exe -m evaluation.benchmark_salad_consensus
.\.venv\Scripts\python.exe -m evaluation.plot_course_search
```

Для SALAD консенсус геометрических совпадений проверяется по двум или более сериям. Пороги выбираются на 294 валидационных кадрах. В отчёте на отдельном наборе из 600 кадров дополнительно показано, сколько промахов содержат эталон в радиусе километра в первых 16 кандидатах и сколько таких эталонов дают ненулевую поддержку SIFT. Отчёты сохраняются в `output/global_course` и `output/belarus_salad_consensus`.

### Уточнение по масштабам и региональным эталонам

Локальный SALAD оценивает кандидатов в радиусах 350, 700, 1100 и 1650 м. При согласии как минимум двух масштабов точка может приблизиться к их общему центру в пределах уже выбранного города. Сравнение на тех же 600 снимках запускается через `python -m evaluation.benchmark_salad_scales`. Предыдущую версию можно запустить с `$env:GEOLOCATE_SALAD_SCALES = '0'`.

В глобальном режиме геометрически подтверждённая точка имеет приоритет. Сходство с уличными кадрами из независимых серий помогает выбрать город внутри Беларуси. Значение `GEOLOCATE_STREETCLIP_REGIONAL=0` отключает региональные подсказки. Отчёт об исходной проверке хранится в `output/streetclip_regional`.

### Проверка семантических подсказок StreetCLIP

`python -m evaluation.audit_streetclip_semantics` сравнивает три варианта текстового поиска на одинаковых эмбеддингах. Режим `script` оценивает письменность независимо от списка стран и учитывает её до выбора страны. Неуверенные признаки, латиница, а также отсутствие читаемых надписей сохраняют исходные оценки. Для воспроизведения прежнего каскадного поправочного коэффициента задайте `GEOLOCATE_STREETCLIP_SEMANTICS=legacy`. Значение `off` отключает подсказки. В отчёте `output/streetclip_semantics` сохранены ответы каждого режима и случаи, где подсказка исправила или ухудшила результат.

Независимый план покрытия можно получить командой `python -m evaluation.plan_diverse_coverage plan`. Он использует действующую галерею и исключает серии валидации и теста. Команда `refresh` проверяет свежие тайлы Mapillary, а `download` сохраняет отобранные файлы в `data/dataset/diverse_coverage_pilot`.

### Покрытие 25 снимков на ячейку

Расширение хранится отдельно в `data/dataset/city_coverage_25`. План учитывает уже выпущенный каталог Минска и Гродно, исключает контрольные серии и распределяет новые снимки между сериями и участками ячейки. В `output/city_coverage_25` сохраняются таблицы до и после загрузки и результаты проверки новых фотографий. Слой уточнения из выпущенного `release.npz` можно отключить переменной `GEOLOCATE_COVERAGE_25=0`.

Если пользователь указал город, приложение использует полный поиск при совпадении с указанным городом. При расхождении выполняется поиск внутри указанного города с повторным использованием признаков загруженного кадра. Сравнение режимов можно повторить через `python -m evaluation.benchmark_belarus_guided_search`. Прежний поиск при ручном выборе города возвращает `GEOLOCATE_GUIDED_REFINEMENT=0`.

Когда у приблизительной точки есть альтернативы, карта сразу показывает до двух зон. Пунктир обозначает радиус 1 км вокруг каждой точки для проверки. Под картой появляются кадры из этих зон, если они доступны в галерее. Зоны можно скрыть переключателем «Показать альтернативные зоны». Сравнение на 600 кадрах воспроизводится через `python -m evaluation.benchmark_belarus_alternative_areas`. Настройки можно отключить через `GEOLOCATE_ALTERNATIVE_AREAS=0`.

В локальном режиме можно добавить второй снимок того же места через поле «Дополнительный ракурс». Пространственное согласие двух кадров уточняет координаты первого снимка. Оценка выполнена на 64 контрольных сериях после подбора параметров на 36 других сериях. Команда `python -m evaluation.benchmark_belarus_sequences` сравнивает один, два и три кадра. Рабочие настройки хранятся в `data/dataset/belarus_sequence_search_v1/release.json`. Значение `GEOLOCATE_BELARUS_SEQUENCE=0` скрывает дополнительную загрузку и возвращает поиск по одному кадру.

```powershell
.\.venv\Scripts\python.exe -m evaluation.coverage_25 plan download refresh plan download plan summary
.\.venv\Scripts\python.exe -m evaluation.benchmark_coverage_25
```

Для глобального режима `evaluation.collect_global_streets` готовит каталог уличных кадров соседних стран и контрольные серии. Вариант `--balanced` сравнивает одинаковое число независимых серий для каждого города. При среднем сходстве от 0,765 по трём сериям и отрыве от второго города от 0,035 региональная гипотеза может стать первым ответом. Прежний ответ сохраняется среди альтернатив. Правило калибруется командой `python -m evaluation.benchmark_streetclip_country_confirmation`. Отчёт содержит результаты на 132 снимках общей выборки и 87 дополнительных белорусских снимках из других серий. Предыдущий порядок ответов можно вернуть через `GEOLOCATE_STREETCLIP_COUNTRY_CONFIRMATION=0`.

Глобальная геометрическая сверка исключает признаки на нижних 6% снимка, где видеорегистраторы часто печатают время и название устройства. Для проверки обеих правок на исходных кадрах запустите `python -m evaluation.verify_streetclip_country_confirmation`. Отчёты сохраняются в `output/streetclip_country_confirmation`.

### Контрольная выборка за пределами Европы

В `data/dataset/world_streets_holdout_v1` хранится независимая выборка Mapillary. В ней по пять кадров из разных серий для каждого из 12 городов Японии, Индии, ЮАР, Бразилии, США и Австралии. Точки внутри города разнесены минимум на 450 м. Выборка используется для оценки и хранится отдельно от индексов приложения.

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark_world_streets_holdout
```

Отчёт в `output/world_streets_holdout` содержит точность по странам и городам, расстояния до эталонных координат и ошибки выбора страны. Команда `python -m evaluation.collect_world_streets_holdout` заполняет недостающие записи через Mapillary при наличии токена.

Город внутри выбранной страны ранжируется по имени, описанию снимка и населению из WorldCities. Геометрически подтверждённая точка и город, подтверждённый поиском по уличным эталонам, сохраняют приоритет. Настройки подобраны на 48 снимках из 12 других городов и проверены на обеих контрольных выборках. Сравнение можно повторить через `python -m evaluation.benchmark_geographic_city_ranking`. Для прежнего ранжирования задайте `GEOLOCATE_STREETCLIP_CITY_RANKING=0`. Отчёт сохраняется в `output/streetclip_geographic_city`.

Команда `python -m evaluation.audit_current_world_regions` сравнивает административные регионы ответов StreetCLIP с полем `admin_name` эталонного города из WorldCities. Результат с метками по каждому кадру сохраняется в `output/current_world_regions/test.json`.

При слабом преимуществе первого ответа StreetCLIP может уточнить страну по оценкам городов из тройки кандидатов. Для смены страны нужна гипотеза из уже показанных альтернатив. Правило проверяется через `python -m evaluation.benchmark_streetclip_country_ranking --guarded`. Для сравнения с прежним порядком ответов задайте `GEOLOCATE_STREETCLIP_COUNTRY_RANKING=0`.

Глобальный поиск сохраняет подсказки уличной галереи среди альтернатив, а свободные места заполняет на основе оценок страны и обновлённых оценок городов StreetCLIP. Переключатель «Показать другие города на карте» отображает их центры по справочнику. Сравнение воспроизводится через `python -m evaluation.benchmark_streetclip_alternatives --protected`, прежний порядок возвращает `GEOLOCATE_STREETCLIP_ALTERNATIVES=0`.

Глобальный поиск предупреждает, когда оценки StreetCLIP дают слабое преимущество выбранной стране или городу. Параметры проверены на двух отложенных выборках. Геометрически подтверждённые места и результаты поиска по уличным эталонам используют собственные пояснения к результату. Для отчёта запустите `python -m evaluation.benchmark_streetclip_support` и `python -m evaluation.benchmark_streetclip_warnings`. Переменная `GEOLOCATE_STREETCLIP_SUPPORT=0` скрывает предупреждения.

Когда по фото вероятен другой административный регион той же страны, он показан отдельной подсказкой рядом с регионом выбранного города. Сравнение по регионам из WorldCities воспроизводится через `python -m evaluation.benchmark_streetclip_regions`. Для отключения подсказки используйте `GEOLOCATE_STREETCLIP_REGIONS=0`.

### Распознавание надписей

В режиме «Весь мир» можно включить «Учитывать читаемые названия на фото». OCR работает локально через языковые пакеты Windows. Точное название без подтверждающего контекста добавляет вариант поиска. Однозначное название рядом с обозначением вокзала или аэропорта может уточнить город внутри уже выбранной страны. Геометрически найденный эталон имеет приоритет.

Команда `python -m evaluation.benchmark_street_ocr --zoom` проверяет OCR на 132 снимках. Команда `python -m evaluation.fit_local_candidate_ranker` сравнивает обучаемый выбор точки с текущим локальным поиском на отложенных пространственных блоках.

Глобальный режим использует StreetCLIP. Отдельный эксперимент с GeoCLIP сохранён в `output/geoclip_world` и отключён от приложения.

## Файлы приложения

- `app.py` и `ui.css` — интерфейс Streamlit.
- `models/geolocator.py` и `models/belarus_v2.py` — локальный DINOv2 и обученные модели города и координат.
- `utils.py` — глобальный StreetCLIP, фотографии и EXIF.
- `dataset_builder/` — ранее подготовленные инструменты для датасета и экспериментов.

Янучек Даниил Александрович, факультет математики и информатики Гродненского государственного университета имени Янки Купалы, 2026 г.
