/*
    Forenix Module 4 - Script & Shell Threat Indicators
    Static pattern detection rules for suspicious shell and script executions.
*/

rule FORENIX_SUSPICIOUS_POWERSHELL {
    meta:
        id = "FORENIX_SUSPICIOUS_POWERSHELL"
        name = "Suspicious PowerShell Execution Indicator"
        category = "Script / Command"
        severity = "MEDIUM"
        description = "Detects obfuscated, encoded, or download-executing PowerShell invocations."
        points = 20
    strings:
        $ps1 = "powershell" nocase
        $enc1 = "-encodedcommand" nocase
        $enc2 = " -enc " nocase
        $enc3 = " -e " nocase
        $nop1 = "-noprofile" nocase
        $hid1 = "-windowstyle hidden" nocase
        $byp1 = "-executionpolicy bypass" nocase
        $dl1 = "downloadstring" nocase
        $dl2 = "downloadfile" nocase
        $iex1 = "iex" nocase
        $iex2 = "invoke-expression" nocase
    condition:
        $ps1 and (
            ($enc1 or $enc2 or $enc3) or
            ($hid1 and $byp1) or
            ($dl1 or $dl2) or
            ($iex1 or $iex2)
        )
}

rule FORENIX_COMMAND_SHELL_EXECUTION {
    meta:
        id = "FORENIX_COMMAND_SHELL_EXECUTION"
        name = "Command Shell & Scripting Host Execution"
        category = "Script / Command"
        severity = "LOW"
        description = "Detects explicit references to Windows command interpreter or Windows Script Host."
        points = 10
    strings:
        $cmd1 = "cmd.exe /c" nocase
        $cmd2 = "cmd.exe /k" nocase
        $wsh1 = "wscript.shell" nocase
        $wsh2 = "cscript.exe" nocase
        $cert = "certutil -urlcache" nocase
    condition:
        any of them
}
