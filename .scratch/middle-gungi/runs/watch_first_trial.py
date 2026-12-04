"""Optuna 미들 study 에서 처음 끝나는(또는 실패하는) 시도를 기다려 상태를 찍는다."""
import time

import optuna

from scripts.optimize import MIDDLE_JOURNAL_PATH, MIDDLE_STUDY_NAME, open_storage

optuna.logging.set_verbosity(optuna.logging.WARNING)
storage = open_storage(MIDDLE_JOURNAL_PATH)
while True:
    study = optuna.load_study(study_name=MIDDLE_STUDY_NAME, storage=storage)
    done = [t for t in study.trials if t.state != optuna.trial.TrialState.RUNNING]
    if done:
        for t in study.trials:
            print(t.number, t.state.name, t.value, t.user_attrs.get("generations"), t.duration)
        break
    time.sleep(60)
