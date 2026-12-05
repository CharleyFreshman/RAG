@echo off
REM Deploy script - push RAG fact-verification project to GitHub
REM Auto-syncs with remote edits before pushing

set PATH=%PATH%;D:\Git\cmd
cd /d "D:\TraeCN\Garth\RAG_NLP\RAG"

for /f "tokens=*" %%i in ('git status --porcelain') do set CHANGES=%%i
if defined CHANGES (
    echo Files changed, committing...
    git add -A
    git commit -m "Update RAG fact-verification project"
) else (
    echo No changes, nothing to commit.
)

git fetch origin main
for /f %%c in ('git rev-list --count main..origin/main') do set BEHIND=%%c
if defined BEHIND if not "%BEHIND%"=="0" (
    echo Remote has %BEHIND% newer commits, integrating...
    git rebase origin/main
    if errorlevel 1 (
        echo.
        echo [CONFLICT] Auto-sync stopped.
        echo   Discard:           git rebase --abort
        echo   Resolve manually:  fix files, git add -A, git rebase --continue
        pause
        exit /b 1
    )
)

git push origin main
if errorlevel 1 (
    echo.
    echo [ERROR] Push failed. Run "git pull --rebase origin main" and retry.
)

pause
