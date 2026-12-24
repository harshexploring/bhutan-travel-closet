#!/bin/sh
# Usual and forecast temperatures from Open-Meteo (no key needed).
# Usage: tools/weather.sh NAME LAT LON ELEVATION_M START END    (dates YYYY-MM-DD)
# History is one long request per place; run places one at a time or the API rate-limits.
q="latitude=$2&longitude=$3&elevation=$4&daily=temperature_2m_max,temperature_2m_min,precipitation_sum&timezone=auto"
echo "$1 forecast"; curl -s "https://api.open-meteo.com/v1/forecast?$q&start_date=$5&end_date=$6"; echo
echo "$1 history"; curl -s "https://archive-api.open-meteo.com/v1/archive?$q&start_date=${HIST_START:-2021-12-20}&end_date=${HIST_END:-2026-01-10}"; echo
