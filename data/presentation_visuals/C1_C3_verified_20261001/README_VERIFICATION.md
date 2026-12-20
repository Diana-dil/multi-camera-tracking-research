# Real WILDTRACK cross-camera verification



Это реальные C1/C3 images и неизменённые bbox/IDs fresh fused baseline. Модели, tracker и association не запускались. GT привязка — только diagnostic verification.



CSV сначала сохранены, затем прочитаны для выбора всех изображений. `verification.csv` содержит все jointly matched GT person-timestamps; `observation_verification.csv` содержит каждый исходный observation, включая unmatched с пустым GT.



Purity = доля dominant GT среди IoU-matched observations. Unmatched не считаются правильными: отдельно указана coverage. Требование успеха: обе камеры имеют тот же dominant GT, matched purity >=95%, не менее пяти подтверждённых пар timestamps.



## success_1.png

GT person **147**, predicted global ID **195**. Frame **00000740**; local C1=352, C3=118; IoU=0.817/0.835.

Подтверждено на **56** timestamps. Matched purity=100.00%; GT match coverage=90.53%; matched observations=258.

Полный список frame_name: 00000295, 00000300, 00000305, 00000310, 00000315, 00000320, 00000325, 00000330, 00000335, 00000340, 00000345, 00000350, 00000355, 00000360, 00000365, 00000370, 00000375, 00000380, 00000385, 00000405, 00000410, 00000415, 00000420, 00000425, 00000430, 00000445, 00000450, 00000455, 00000460, 00000465, 00000485, 00000500, 00000515, 00000710, 00000715, 00000720, 00000725, 00000730, 00000735, 00000740, 00000745, 00000750, 00000755, 00000760, 00000815, 00000820, 00000825, 00000830, 00000835, 00000840, 00000845, 00000850, 00000855, 00000865, 00000870, 00000875



## success_2.png

GT person **617**, predicted global ID **1078**. Frame **00001230**; local C1=628, C3=641; IoU=0.852/0.880.

Подтверждено на **44** timestamps. Matched purity=100.00%; GT match coverage=74.36%; matched observations=116.

Полный список frame_name: 00001225, 00001230, 00001235, 00001240, 00001245, 00001250, 00001265, 00001270, 00001380, 00001385, 00001390, 00001395, 00001400, 00001415, 00001425, 00001430, 00001435, 00001440, 00001445, 00001450, 00001465, 00001470, 00001480, 00001485, 00001490, 00001495, 00001500, 00001505, 00001510, 00001515, 00001520, 00001525, 00001535, 00001540, 00001545, 00001550, 00001555, 00001560, 00001570, 00001575, 00001580, 00001585, 00001590, 00001595



## success_3.png

GT person **1**, predicted global ID **75**. Frame **00000080**; local C1=46, C3=45; IoU=0.890/0.751.

Подтверждено на **24** timestamps. Matched purity=100.00%; GT match coverage=40.00%; matched observations=60.

Полный список frame_name: 00000040, 00000045, 00000050, 00000055, 00000060, 00000065, 00000070, 00000075, 00000080, 00000085, 00000090, 00000095, 00000100, 00000110, 00000115, 00000130, 00000135, 00000145, 00000150, 00000155, 00000160, 00000165, 00000170, 00000185



## failure.png

GT person 115; frame 00000445; C1 local/global 201/367, C3 local/global 220/378; IoU 0.892/0.897. Это два GT-matched observations одного человека с разными predicted global IDs.



## verified_temporal_demo.gif

Global ID 195, dominant GT person 147; 20 consecutive development timestamps 00000290—00000385, шаг 5. В этом окне 19 timestamps подтверждены в обеих камерах. Рисуются только существующие observations; отсутствующий bbox не интерполируется. Сохранённые неподтверждённые/ошибочные GT привязки не исправляются; подпись всегда сообщает фактический match. 650 ms на кадр — демонстрационное замедление.



Полные таблицы: verification.csv, observation_verification.csv, global_id_purity.csv, temporal_observations.csv. SHA256 источников и точный selection policy: evidence.json.