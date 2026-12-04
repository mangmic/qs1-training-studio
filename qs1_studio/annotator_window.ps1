$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName UIAutomationClient, UIAutomationTypes
$root = [Windows.Automation.AutomationElement]::FromHandle([IntPtr]([long]$env:QS1_ANNOTATOR_WINDOW))
$children = [Windows.Automation.TreeScope]::Children
$descendants = [Windows.Automation.TreeScope]::Descendants
$all = [Windows.Automation.Condition]::TrueCondition

if ($env:QS1_ANNOTATOR_PRESERVE -eq '1') {
    $on = [Windows.Automation.OrCondition]::new(
        [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Replace (On)'),
        [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, $env:QS1_REPLACE_ON_KO))
    $button = $root.FindFirst($descendants, $on)
    if ($button -and $button.Current.IsEnabled -and -not $button.Current.IsOffscreen) {
        $toggle = $null
        if ($button.TryGetCurrentPattern([Windows.Automation.TogglePattern]::Pattern, [ref]$toggle)) {
            $toggle.Toggle()
        } else {
            $button.GetCurrentPattern([Windows.Automation.InvokePattern]::Pattern).Invoke()
        }
        'preserved'
    } else {
        $off = [Windows.Automation.OrCondition]::new(
            [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, 'Replace (Off)'),
            [Windows.Automation.PropertyCondition]::new([Windows.Automation.AutomationElement]::NameProperty, $env:QS1_REPLACE_OFF_KO))
        $button = $root.FindFirst($descendants, $off)
        if ($button -and -not $button.Current.IsOffscreen) { 'already-preserved' }
    }
    return
}

$listType = [Windows.Automation.PropertyCondition]::new(
    [Windows.Automation.AutomationElement]::ControlTypeProperty, [Windows.Automation.ControlType]::List)
$fileList = $root.FindAll($descendants, $listType) |
    Where-Object { $_.Current.AutomationId -like '*.FileList' } | Select-Object -First 1
if (-not $fileList) { throw 'X-AnyLabeling FileList was not found' }
$activeImage = $env:QS1_ANNOTATOR_ACTIVE
$expectedCount = [int]$env:QS1_ANNOTATOR_COUNT
function Get-FileItems {
    $fileList.FindAll($children, $all) |
        Where-Object { $_.Current.ControlType -eq [Windows.Automation.ControlType]::ListItem }
}
$items = @(Get-FileItems)
$paths = [System.Collections.Generic.List[string]]::new()
$seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
$window = [long]$env:QS1_ANNOTATOR_WINDOW
if ($items.Count -lt $expectedCount) {
    # Qt UI Automation exposes the rows in the viewport. Send native messages
    # to the file list bounds without moving the user's mouse pointer.
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class Qs1FileListScroll {
    [DllImport("user32.dll")] private static extern bool PostMessage(IntPtr hWnd, uint msg, UIntPtr wParam, IntPtr lParam);
    [DllImport("user32.dll")] private static extern bool SystemParametersInfo(uint action, uint param, out uint value, uint flags);
    public static uint WheelLines() {
        uint lines;
        return SystemParametersInfo(0x68, 0, out lines, 0) ? lines : 3;
    }
    public static bool Wheel(long hwnd, int x, int y, int delta) {
        return PostMessage(new IntPtr(hwnd), 0x020A, new UIntPtr((uint)(delta & 65535) << 16),
                           new IntPtr((y & 65535) << 16 | (x & 65535)));
    }
}
'@
    $bounds = $fileList.Current.BoundingRectangle
    $x = [int]($bounds.Left + $bounds.Width / 2)
    $y = [int]($bounds.Top + $bounds.Height / 2)
    $lines = [Qs1FileListScroll]::WheelLines()
    $wheel = if ($lines -eq [uint32]::MaxValue) { 120 } else {
        120 * [Math]::Max(1, [Math]::Floor(($items.Count - 1) / [Math]::Max(1, $lines)))
    }
}

function Move-FileList([int]$delta, [string]$last) {
    if (-not [Qs1FileListScroll]::Wheel($window, $x, $y, $delta)) {
        throw 'Cannot scroll the FileList'
    }
    for ($attempt = 0; $attempt -lt 10; $attempt++) {
        Start-Sleep -Milliseconds 60
        $visible = @(Get-FileItems)
        if ($visible.Count -and $visible[-1].Current.Name -ne $last) { break }
    }
    $visible
}
if ($wheel -and $items.Count -lt $expectedCount) {
    do {
        $first = $items[0].Current.Name
        $items = @(Move-FileList 24000 $items[-1].Current.Name)
    } while ($items.Count -and $items[0].Current.Name -ne $first)
}
do {
    $before = $paths.Count
    foreach ($item in $items) {
        $path = $item.Current.Name
        if ($seen.Add($path)) { $paths.Add($path) }
    }
    if ($paths.Count -ge $expectedCount -or $before -eq $paths.Count -or -not $wheel) { break }
    $items = @(Move-FileList (-$wheel) $items[-1].Current.Name)
} while ($items.Count)
if ($paths.Count -ne $expectedCount -or -not $seen.Contains($activeImage)) {
    throw "FileList verification incomplete: $($paths.Count)/$expectedCount"
}
if ($wheel) {
    [void][Qs1FileListScroll]::Wheel($window, $x, $y, 24000)
}
ConvertTo-Json -InputObject $paths.ToArray() -Compress
