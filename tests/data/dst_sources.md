# DST regression source rows

The two CSVs contain four rows per BA per 2024 transition. `transition` and the LCD `ba_id` are fixture labels. EIA columns are copied from the BALANCE CSVs in the [PUDL EIA-930 archive, record 14252683](https://zenodo.org/records/14252683). The EIA fixture contains only timestamp and BA columns.

NOAA LCDv2 station CSVs supply the unmodified `DATE`, dry-bulb temperature, and `REM` fields. The METAR timestamp in `REM` identifies the UTC observation hour, including both copies of the repeated civil hour.

- [MISO, Chicago O'Hare](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00094846_2024.csv)
- [AZPS, Phoenix airport](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00023183_2024.csv)
- [ISNE, Boston Logan](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00014739_2024.csv)
- [SOCO, Atlanta Hartsfield](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00013874_2024.csv)
- [PACE, Spokane, the existing mapping](https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2024/LCD_USW00024157_2024.csv)

The ISD fixture contains three original Tampa observation records, including a
UTC hour absent from the LCD METAR subset. The parser reads the documented UTC,
temperature, and quality fields. [Tampa 2024 ISD archive](https://www.ncei.noaa.gov/pub/data/noaa/2024/722110-12842-2024.gz) · [ISD field documentation](https://www.ncei.noaa.gov/pub/data/noaa/isd-format-document.pdf)
