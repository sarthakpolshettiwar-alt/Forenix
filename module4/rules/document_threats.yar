/*
    Forenix Module 4 - Document Threat Indicators
    Static pattern detection rules for Office macro auto-execution and PDF dynamic actions.
*/

rule FORENIX_OFFICE_AUTO_RUN_MACRO {
    meta:
        id = "FORENIX_OFFICE_AUTO_RUN_MACRO"
        name = "Office Document Auto-Execution Macro Trigger"
        category = "Office Document"
        severity = "HIGH"
        description = "Detects VBA macro auto-run event handlers that trigger immediately upon document open."
        points = 30
    strings:
        $auto1 = "AutoOpen" nocase
        $auto2 = "Workbook_Open" nocase
        $auto3 = "Document_Open" nocase
        $auto4 = "Auto_Close" nocase
        $auto5 = "Document_Close" nocase
    condition:
        any of them
}

rule FORENIX_PDF_SUSPICIOUS_JAVASCRIPT {
    meta:
        id = "FORENIX_PDF_SUSPICIOUS_JAVASCRIPT"
        name = "Suspicious PDF JavaScript Directives"
        category = "PDF Document"
        severity = "MEDIUM"
        description = "Detects PDF JavaScript objects or exploitation primitives."
        points = 20
    strings:
        $js1 = "/JavaScript" ascii
        $js2 = "/JS" ascii
        $api1 = "app.launchURL" ascii nocase
        $api2 = "util.printf" ascii nocase
    condition:
        ($js1 or $js2) and ($api1 or $api2)
}

rule FORENIX_PDF_LAUNCH_ACTION {
    meta:
        id = "FORENIX_PDF_LAUNCH_ACTION"
        name = "PDF Launch Action Directive"
        category = "PDF Document"
        severity = "HIGH"
        description = "Detects PDF /Launch action objects designed to trigger external processes."
        points = 35
    strings:
        $launch = "/Launch" ascii
        $action = "/Action" ascii
        $win = "/Win" ascii
    condition:
        $launch and ($action or $win)
}
