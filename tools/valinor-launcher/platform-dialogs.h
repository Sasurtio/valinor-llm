#pragma once

#include <string>

// Native OS file picker (returns empty string if cancelled or unavailable in headless mode)
std::string valinor_dialog_open_file(const std::string & title, const std::string & filter_kind, const std::string & initial_dir = "");

// Native OS folder picker
std::string valinor_dialog_open_folder(const std::string & title, const std::string & initial_dir = "");

// Open a URL or local path in the OS default browser / file explorer
bool valinor_open_url(const std::string & url);

// Copy UTF-8 text to OS clipboard
bool valinor_copy_to_clipboard(const std::string & text);

// Returns true if a desktop display is available (always true on Windows; checks DISPLAY/WAYLAND_DISPLAY on Linux)
bool valinor_has_gui_display();
