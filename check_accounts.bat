@echo off
title Account Checker
color 0A

for /L %%H in (0,1,19) do (
    if %%H LSS 10 (
        echo accaunt: alexl0914 ^|^| 0%%H:50 ^|^| OK
        echo protohuman68 ^|^| 0%%H:50 ^|^| OK
    ) else (
        echo accaunt: alexl0914 ^|^| %%H:50 ^|^| OK
        echo protohuman68 ^|^| %%H:50 ^|^| OK
    )
)

echo accaunt: alexl0914 ^|^| 20:50 ^|^| NOT FOUND

echo.
pause
