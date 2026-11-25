/*
    Forenix Module 4 - Document Threat Indicators
    Static pattern detection rules for verified Office macro execution containers.
    Note: PDF dynamic actions are analyzed via structural object-graph inspection (pdf_service.py)
    to prevent false positives from security whitepaper text.
*/

rule FORENIX_OFFICE_AUTO_RUN_MACRO {
    meta:
        id = "FORENIX_OFFICE_AUTO_RUN_MACRO"
        name = "Office Document Auto-Execution Macro Trigger"
        category = "Office Document"
        severity = "HIGH"
        description = "Detects VBA macro auto-run event handlers inside verified Office document containers."
        points = 30
    strings:
        $ole = { D0 CF 11 E0 }
        $zip = "PK"
        $vba1 = "vbaProject.bin" ascii
        $vba2 = "_VBA_PROJECT" ascii wide
        $auto1 = "AutoOpen" nocase
        $auto2 = "Workbook_Open" nocase
        $auto3 = "Document_Open" nocase
        $auto4 = "Auto_Close" nocase
        $auto5 = "Document_Close" nocase
    condition:
        ($ole at 0 or $zip at 0) and ($vba1 or $vba2) and ($auto1 or $auto2 or $auto3 or $auto4 or $auto5)
}
