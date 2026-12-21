#!/bin/bash
git add -A
git commit -m "auto: update voice-shop-agent $(date '+%Y-%m-%d %H:%M')" || echo "nothing to commit"
git push origin main || echo "push failed - check remote"
