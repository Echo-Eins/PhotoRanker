; Хуки установщика NSIS самостоятельной сборки для Windows (docs/DESKTOP.md, раздел 14).
;
; Сервер внутри приложения (Python, ONNX Runtime, OpenCV, а в компоненте OSEDiff — torch)
; требует распространяемый пакет Visual C++ 2015–2022 x64 (msvcp140.dll и др.): во встроенном
; Python есть только vcruntime140. Ставится один раз на машину, нужны права администратора —
; запрос UAC; уже стоит такой же или новее — ничего не делается.

!define VCREDIST_KEY "SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
!define VCREDIST_MIN_BLD 35211 ; 14.44.35211 — версия, с которой проверена сборка

!macro PR_VCREDIST_PRESENT OUT
  SetRegView 64
  ReadRegDWORD $R8 HKLM "${VCREDIST_KEY}" "Installed"
  ReadRegDWORD $R9 HKLM "${VCREDIST_KEY}" "Bld"
  SetRegView lastused
  StrCpy ${OUT} 0
  ${If} $R8 == 1
  ${AndIf} $R9 >= ${VCREDIST_MIN_BLD}
    StrCpy ${OUT} 1
  ${EndIf}
!macroend

; Место на диске: среда сервера с моделями — около 2,2 ГБ. В тихом режиме (/S, обновления)
; NSIS места не проверяет и при ошибке записи останавливается на середине — проверить заранее.
!define PR_NEED_MB 3000

!macro NSIS_HOOK_PREINSTALL
  ${GetRoot} "$INSTDIR" $R6
  ${DriveSpace} "$R6\" "/D=F /S=M" $R5
  ${If} $R5 < ${PR_NEED_MB}
    IfSilent +2
    MessageBox MB_ICONSTOP|MB_OK "На диске $R6 мало места: PhotoRanker нужно около 3 ГБ, свободно $R5 МБ.$\r$\nОсвободите место и запустите установку снова."
    SetErrorLevel 3
    Quit
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTINSTALL
  !insertmacro PR_VCREDIST_PRESENT $R7
  ${If} $R7 != 1
    DetailPrint "Устанавливается распространяемый пакет Visual C++ 2015–2022…"
    ; установщик Microsoft требует прав администратора: runas — запрос UAC
    ExecShellWait "runas" "$INSTDIR\vc_redist.x64.exe" "/install /quiet /norestart" SW_HIDE
    !insertmacro PR_VCREDIST_PRESENT $R7
    ${If} $R7 != 1
      IfSilent +2
      MessageBox MB_ICONEXCLAMATION|MB_OK "Распространяемый пакет Visual C++ 2015–2022 (x64) не установлен — без него сервер PhotoRanker не запустится.$\r$\nПоставьте его вручную: $INSTDIR\vc_redist.x64.exe"
      Goto pr_vc_keep
    ${EndIf}
  ${EndIf}
  Delete "$INSTDIR\vc_redist.x64.exe"
  pr_vc_keep:
!macroend
