@echo off
cd /d "%~dp0"
echo Running tests and the reranker eval. The first run downloads about 180 MB.
call gradlew.bat test :neural:test --console=plain > test.log 2>&1
call gradlew.bat :neural:neural --args="rerank" --console=plain -q > rerank.log 2>&1
type rerank.log
pause
