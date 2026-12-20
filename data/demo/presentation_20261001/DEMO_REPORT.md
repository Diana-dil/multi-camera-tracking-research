# DEMO-2

Источник: fresh development end-to-end outputs `data\evaluation\end_to_end\C1_C3_development_fresh_20261001`. Отдельного fresh demo-run нет; модели и association не перезапускались.

- Основное видео: `00001475`—`00001595`, 25 timestamps, 2 fps. Все сохранённые tracked observations C1/C3, включая короткие и не объединённые треки.
- Focus: GT person **115**, C1 local **471**, C3 local **424**, GLOBAL **714**. Подтверждено на **20 consecutive timestamps** `00001500`—`00001595` по IoU>=0.5. Выбор автоматический: самый длинный consecutive segment с фиксированными разными local IDs, одним global ID и matched purity>=95%; показаны первые максимум 30 timestamps.
- Failure: GT person **115**, frame **00000445**, C1 local/global **201/367**, C3 **220/378**. Автоматически выбран по наибольшему минимальному IoU двух камер.
- Созданы `01_full_system.mp4`, `02_focus_success.mp4`, `03_failure_example.png`, `verification.csv`, `success_summary.csv`, `WHAT_TO_SAY.md`.
- Ground-plane video пропущено, чтобы сохранить простой двухкамерный demo.
- Все люди остаются видимы в focus и failure: остальные predictions менее акцентированы, но не отфильтрованы. GT boxes отсутствуют. GT identity в focus — только маленькая verification подпись.
- ID вручную не назначались; bbox взяты из global observations; интерполяции и коррекции ошибок нет. В видео показан результат local tracker/association, а не отдельный detector overlay.
- Оба MP4 полностью декодированы и проверены на количество кадров. Исходные CSV SHA256 не изменились. Validation/test images/annotations не читались. Commit не сделан.

Проверки: targeted visualizer tests — 3 passed; полный pytest — 132 passed. `git diff --check` без ошибок; Git сообщает только предупреждение LF/CRLF для изменённого visualizer. Визуально просмотрены decoded video frames. MP4: 1920×650, 2 fps; основной ролик 12.5 s, focus 10 s.
