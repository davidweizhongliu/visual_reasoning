#!/usr/bin/env bash
cd /home/ubuntu/video/visual_reasoning
echo "waiting for vlm4d100_bare_01 to finish..."
until grep -q "one-hour rule" runs/vlm4d100_bare_01.log 2>/dev/null; do sleep 30; done
while pgrep -f "run_eval.py.*vlm4d100_bare_01" >/dev/null; do sleep 15; done
echo "starting v5 at $(date -u)"
set -a; for f in ~/.secrets/*.env; do . "$f"; done; set +a
cd harness
VT_SANDBOX_HIDE=/mnt/video/vtdev .venv/bin/python run_eval.py --dataset ../datasets/vlm4d --runs ../runs --name vlm4d100_vtools_v05_01 \
  --workers 12 --vtools --overview --origins --reconcile --speech-overview --index 11 --index 19 --index 25 --index 95 --index 109 --index 118 --index 196 --index 213 --index 223 --index 259 --index 283 --index 329 --index 379 --index 398 --index 425 --index 437 --index 445 --index 480 --index 490 --index 511 --index 543 --index 545 --index 556 --index 603 --index 647 --index 651 --index 664 --index 671 --index 677 --index 680 --index 685 --index 705 --index 712 --index 800 --index 814 --index 815 --index 833 --index 840 --index 892 --index 917 --index 938 --index 945 --index 946 --index 986 --index 1009 --index 1030 --index 1051 --index 1062 --index 1072 --index 1082 --index 1097 --index 1099 --index 1126 --index 1129 --index 1132 --index 1140 --index 1161 --index 1170 --index 1174 --index 1181 --index 1192 --index 1206 --index 1208 --index 1239 --index 1243 --index 1248 --index 1298 --index 1324 --index 1328 --index 1352 --index 1372 --index 1386 --index 1394 --index 1415 --index 1461 --index 1464 --index 1492 --index 1505 --index 1551 --index 1574 --index 1593 --index 1601 --index 1631 --index 1670 --index 1676 --index 1681 --index 1691 --index 1697 --index 1703 --index 1705 --index 1710 --index 1711 --index 1737 --index 1742 --index 1746 --index 1751 --index 1771 --index 1800 --index 1803 --index 1812 2>&1 | tee -a ../runs/vlm4d100_vtools_v05_01.log
.venv/bin/python score.py ../runs/vlm4d100_vtools_v05_01 2>&1 | tee -a ../runs/vlm4d100_vtools_v05_01.log
