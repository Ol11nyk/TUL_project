# Explanation

## About colums

For full information, consider visiting https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset/data.

Here is explanation on a few of columns:

- diet_score : Explain diet quality that was calculated.
- hypertension_history : high blood pressure (usually 140/90 mmHg or higher)
- cardiovascular_history : heart diseases
-

## About datatypes and updates

When I first created the `diabetes_dataset` table using SQL commands, I was not aware of PostgreSQL-specific differences in data type names and behaviors.  
As a result, the initial version of the table used generic SQL types such as `FLOAT`, which do not exist directly in PostgreSQL.

After that, I made the adjustments directly in **pgAdmin4**, where I altered the columns to use the correct PostgreSQL data types. After that, the corrected database was connected.

---

## About datatypes

PostgreSQL uses slightly different names or precisions in some cases for SQL data types. Below is a concise overview of the main differences that affected this project.

### 1. Numeric Types

| Standard SQL Type | PostgreSQL Equivalent        | Description                                                                                                                                                                                                                                     |
| ----------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `FLOAT`           | `DOUBLE PRECISION` or `REAL` | PostgreSQL does not have a plain `FLOAT` keyword. Instead, it provides two options: `REAL` (4 bytes, lower precision) and `DOUBLE PRECISION` (8 bytes, higher precision). For analytical data with decimals, `DOUBLE PRECISION` is recommended. |
| `INTEGER`         | `INTEGER` (or `INT`)         | Same in both SQL and PostgreSQL. Used for whole numbers only.                                                                                                                                                                                   |
| `NUMERIC(p, s)`   | `NUMERIC(p, s)`              | Supported in both. Use this when exact decimal precision is needed, such as financial or scientific data.                                                                                                                                       |

**Example fix used in pgAdmin:**

```sql
ALTER TABLE diabetes_dataset
ALTER COLUMN diet_score TYPE DOUBLE PRECISION;
```

### 2. Some practical notes:

- pgAdmin4 automatically translates common SQL types into PostgreSQL-native equivalents.
- Always ensure that numeric columns match the data in the CSV file — use `DOUBLE PRECISION` or `REAL` for decimal values and `INTEGER` for whole numbers.
- Text fields with longer words or phrases should have a sufficient `VARCHAR` length or use `TEXT`.
- You can also modify column data types directly in the **pgAdmin4 GUI** without using SQL commands:  
  ![Data Types in pgAdmin4](../codes/images/pgAdmintypes.png)

Для знаходження depth ми повинні будемо провести tree prunning or constrains
Проблема із SQLAlchemy та переводом у str 3_Mode.....
Декілька нових проблем, diagnosed_diabetes чи diabetes_stage? Що брати, окрім того у моделі на стадії немає Type 1 та гестиційного(діабет у вагітних). Проігнорувати та виписати в аналітиці чи просто поміняти модель?
Diabetes Type 1 can be undiagnosed???
