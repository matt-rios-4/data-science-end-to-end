-- Ejercicio 3 (GrantMatch): muestra de la OBT para explorar localmente.
-- Ejecutar en un worksheet de Snowflake (rol PSET2_ROLE, warehouse PSET2_WH),
-- luego Download -> CSV y guardar como  datos_proyecto/obt_muestra.csv
-- Se excluyen textos largos y listas (author_keys, abstract...) que no sirven para un EDA numerico.
SELECT
    award_key, work_key, label,
    funder_name, funder_country_code, is_global_south, funding_type,
    lead_institution_country_code, lead_institution_type,
    award_domain_name, award_field_name,
    award_start_year, amount, currency, amount_usd, duration_days,
    funded_outputs_count, institutions_count, is_amount_invalid, has_inconsistent_dates, has_description,
    publication_year, work_type, language, cited_by_count, fwci, is_retracted, authors_count,
    has_abstract, work_domain_name, work_field_name, linked_authors_count
FROM PSET2_DB.OBT.OBT_AWARD_WORK
SAMPLE (100000 ROWS);
