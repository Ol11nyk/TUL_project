# Python-конвертер
with open("G:/TUL/project/csv_files/diabetes_dataset.csv", "r", encoding="utf-8") as f:
    data = f.read()

with open("G:/TUL/project/csv_files/diabetes_dataset_win1250.csv", "w", encoding="cp1250") as f:
    f.write(data)
