# Export report/report.docx to report/report.pdf with Microsoft Word (needs Word installed).
# Usage (from the project root): powershell -ExecutionPolicy Bypass -File tools/docx_to_pdf.ps1
$root = Split-Path -Parent $PSScriptRoot
$docx = Join-Path $root "report\report.docx"
$pdf = Join-Path $root "report\report.pdf"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0                                   # wdAlertsNone: never wait on a hidden dialog
try {
    # Open(FileName, ConfirmConversions, ReadOnly, AddToRecentFiles, ..., Visible=false, OpenAndRepair=false, ..., NoEncodingDialog=true)
    $doc = $word.Documents.Open($docx, $false, $true, $false, "", "", $false, "", "", 0, 0, $false, $false, 0, $true)
    $doc.ExportAsFixedFormat($pdf, 17)                    # 17 = wdExportFormatPDF
    $doc.Close($false)
    Write-Output "wrote $pdf"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
