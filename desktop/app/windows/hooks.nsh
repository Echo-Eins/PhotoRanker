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
; язык установки: 1049 — русский (Windows по-русски), иначе английский (первый в списке)
!define PR_RU 1049

!macro NSIS_HOOK_PREINSTALL
  ${GetRoot} "$INSTDIR" $R6
  ${DriveSpace} "$R6\" "/D=F /S=M" $R5
  ${If} $R5 < ${PR_NEED_MB}
    ${IfNot} ${Silent}
      ${If} $LANGUAGE == ${PR_RU}
        MessageBox MB_ICONSTOP|MB_OK "На диске $R6 мало места: PhotoRanker нужно около 3 ГБ, свободно $R5 МБ.$\r$\nОсвободите место и запустите установку снова."
      ${Else}
        MessageBox MB_ICONSTOP|MB_OK "Not enough space on drive $R6: PhotoRanker needs about 3 GB, $R5 MB free.$\r$\nFree up some space and run the installer again."
      ${EndIf}
    ${EndIf}
    SetErrorLevel 3
    Quit
  ${EndIf}
!macroend

!macro NSIS_HOOK_POSTINSTALL
  !insertmacro PR_VCREDIST_PRESENT $R7
  ${If} $R7 != 1
    ${If} $LANGUAGE == ${PR_RU}
      DetailPrint "Устанавливается распространяемый пакет Visual C++ 2015–2022…"
    ${Else}
      DetailPrint "Installing the Visual C++ 2015–2022 Redistributable…"
    ${EndIf}
    ; установщик Microsoft требует прав администратора: runas — запрос UAC
    ExecShellWait "runas" "$INSTDIR\vc_redist.x64.exe" "/install /quiet /norestart" SW_HIDE
    !insertmacro PR_VCREDIST_PRESENT $R7
    ${If} $R7 != 1
      ${IfNot} ${Silent}
        ${If} $LANGUAGE == ${PR_RU}
          MessageBox MB_ICONEXCLAMATION|MB_OK "Распространяемый пакет Visual C++ 2015–2022 (x64) не установлен — без него сервер PhotoRanker не запустится.$\r$\nПоставьте его вручную: $INSTDIR\vc_redist.x64.exe"
        ${Else}
          MessageBox MB_ICONEXCLAMATION|MB_OK "The Visual C++ 2015–2022 Redistributable (x64) is not installed — the PhotoRanker server won't start without it.$\r$\nInstall it manually: $INSTDIR\vc_redist.x64.exe"
        ${EndIf}
      ${EndIf}
      Goto pr_vc_keep
    ${EndIf}
  ${EndIf}
  Delete "$INSTDIR\vc_redist.x64.exe"
  pr_vc_keep:
!macroend
