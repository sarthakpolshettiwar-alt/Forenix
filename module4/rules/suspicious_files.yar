/*
    Forenix Module 4 - Suspicious Binary & Payload Indicators
    Static pattern detection rules for downloaders, injection capabilities, and embedded binaries.
*/

rule FORENIX_SUSPICIOUS_DOWNLOADER {
    meta:
        id = "FORENIX_SUSPICIOUS_DOWNLOADER"
        name = "Suspicious Network Stager / Downloader Primitive"
        category = "Network / Stager"
        severity = "MEDIUM"
        description = "Detects network retrieval APIs coupled with file dropping or execution indicators."
        points = 25
    strings:
        $api1 = "URLDownloadToFile" ascii wide
        $api2 = "WinHttp.WinHttpRequest" ascii wide nocase
        $api3 = "MSXML2.ServerXMLHTTP" ascii wide nocase
        $cmd1 = "bitsadmin /transfer" ascii wide nocase
        $cmd2 = "curl -O" ascii wide nocase
    condition:
        any of them
}

rule FORENIX_PROCESS_INJECTION_STRINGS {
    meta:
        id = "FORENIX_PROCESS_INJECTION_STRINGS"
        name = "Process Injection API References"
        category = "Process Injection"
        severity = "HIGH"
        description = "Detects combinations of API references indicative of remote process memory injection."
        points = 30
    strings:
        $mz = "MZ"
        $va = "VirtualAllocEx" ascii wide
        $wpm = "WriteProcessMemory" ascii wide
        $crt = "CreateRemoteThread" ascii wide
        $nt1 = "NtCreateThreadEx" ascii wide
        $nt2 = "NtWriteVirtualMemory" ascii wide
    condition:
        $mz at 0 and (($va and $wpm) or $crt or $nt1 or $nt2)
}

rule FORENIX_EMBEDDED_EXECUTABLE_IN_STREAM {
    meta:
        id = "FORENIX_EMBEDDED_EXECUTABLE_IN_STREAM"
        name = "Embedded Portable Executable (MZ Header) Signature"
        category = "Embedded Payload"
        severity = "MEDIUM"
        description = "Detects DOS executable header and standard DOS stub string embedded inside non-executable container."
        points = 25
    strings:
        $mz = "MZ"
        $dos_stub = "This program cannot be run in DOS mode" ascii
    condition:
        $dos_stub and not ($mz at 0)
}
