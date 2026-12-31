#!/bin/sh
cd "$(dirname "$0")"; T="$1"
until grep -q READY "$T"; do sleep 1; done
sh run.sh 45 4 A 2>&1 | grep -v -i warn | tee runA.log & sh run.sh 45 4 B 2>&1 | grep -v -i warn | tee runB.log & wait; echo ALLDONE | tee -a runA.log
