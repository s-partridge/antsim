# Coding Style Guide

## Documentation Style

### Docstrings vs Comments
The purpose of a docstring is to inform the reader on how to *use* a function, class, or module.
The purpose of inline and block comments to explain *what* a code segment does or *how* it does it.

Function dosctrings document *usage*.
Class dosctrings document class *usage*.
Module docstrings document module *usage*.
Block comments document code *functionality* *for that block*
Inline comments document immediate *functionality* *for that line*

### Docstring Format
Use Sphinx-style docstrings for all classes and functions.
ALWAYS prefer docstrings over block comments for functions and classes.
This format utilizes `:param:`, `:type:`, `:returns:`, `:rtype:`, `:raises:`, and `:ivar:` directives.
Make use of section `====` and subsection `----` formatting as appropriate.

### Documentation Verbosity
The purpose of documentation is to clearly and concisely describe to the reader either what a piece of code does or what it is for. Documentation should not use marketing language, advertize features, or elaborate on functionality outside of the current scope.

### Triple-Quote Usage
Use triple double quotes (`"""`) for all docstrings. Place the opening quotes on the line after the function or class definition, and close with quotes on their own line.

### Module Documentation
All modules must include a concise module-level docstring that provides an overview of the module's purpose, key components, and entry points.
Prefer brevity while maintaining clarity. Do not use marketing language.
Structure the docstring with:

1. Brief module description
2. Concise explanation of module functionality and design principles
3. Classes section listing major classes with brief descriptions
4. Entry Point section (if applicable) listing main functions

Example:
```python
"""
Main application window and user interface framework for PromptConstruct.

This module provides the entry point and primary user interface components for
PromptConstruct. The interface features a three-panel layout with a central
conversation area flanked by dockable sidebars for conversation navigation
and system prompt management.

Classes:
- MainFrame: Primary application window implementing the multi-panel interface
- LLMApp: Application controller managing the wxPython event loop and initialization

Entry Point:
- main(): Application bootstrap function
"""
```

### Class Documentation

#### Class-Level Docstrings
Class docstrings must include a brief description of the class purpose, followed by a concise description of its functionality and design. Use `:ivar:` and `:vartype:` directives to document all instance variables.
ALWAYS Prefer brevity while maintaining clarity. Do not use marketing language.
If a class is sufficiently complex, group instance variable documentation into logical sections and subsections with RST headers.

Example:
```python
class MainFrame(wx.Frame):
    """
    Primary application window, consisting of a multi-panel interface for LLM conversation management.

    The interface is made up of three components:
    - A content panel, which contains all messages within a single conversation
    - A system prompt panel containing modular system prompt sections
    - A conversation panel containing a list of all saved conversations

    All panels support docking, floating, and resizing operations, allowing users to customize
    their workspace according to their preferences and workflow requirements.
    
    Layout Components
    =================

    :ivar manager: AUI manager for advanced panel layout and docking capabilities
    :vartype manager: wx.aui.AuiManager
    :ivar content_panel: Main panel containing conversation display and input controls
    :vartype content_panel: wx.Panel
    
    Content Panel
    -------------

    :ivar content_sizer: Layout manager for content panel organization
    :vartype content_sizer: wx.BoxSizer
    ...
    """
```

#### Class/Instance Variable Documentation  
Document all public variables using `:cvar:` or `:ivar:` for the variable name and `:vartype:` for the type. Provide clear, descriptive text and include examples in parentheses where helpful.

### Function Documentation

#### Function Descriptions
Begin function docstrings with a concise description of what the function does, using imperative mood ("Add a message" not "Adds a message"). *If necessary,* follow up with a more detailed explanation. Prefer brevity while maintaining clarity. Do not use marketing language. Unless it is relevant to the caller, do not explain internal functionality in the docstring; prefer inline comments for this.

#### Parameter Documentation
Document all parameters using `:param name: description` and `:type name: type`. Include default values in the description when applicable.

Example:
```python
def insert_message(self, text, sender="user", index=None):
    """
    Insert a new message at a specific position in the conversation.
    
    :param text: The text content of the message
    :type text: str
    :param sender: The sender of the message
    :type sender: str
    :param index: The position to insert the message. If None, appends to the end. Defaults to None.
    :type index: int or None
    """
```

#### Return Value Documentation
Document return values using `:returns:` for description and `:rtype:` for type. Be specific about the structure of returned data.

#### Exception Documentation
Document exceptions that may be raised using `:raises ExceptionType: description`. Focus on exceptions that callers should handle.

### Comment Style

#### Block Comments
Use block comments to explain complex algorithms, business logic, or multi-step operations. Each line should start with `#` followed by a space. Use block comments before code sections to explain the overall purpose or approach.

Example:
```python
# Create the center content panel, which will contain all the elements for a single conversation
self.content_panel = wx.Panel(self)
# Create the sizer for the panel
self.content_sizer = wx.BoxSizer(wx.VERTICAL)
```

#### Inline Comments
Use inline comments to explain the purpose or context of code if their use is clearer than block comments. Generally, prefer block comments.

Example:
```python
self.messages = [] # List of message dicts with sender and content
self.manager = wx.aui.AuiManager(self) # Advanced UI manager for dockable panels
```


#### TODO Comments
Use TODO comments to document unimplemented features, known limitations, or mark work items. Place TODO comments at the beginning of function docstrings when the entire function is a placeholder, or within the function body for specific missing functionality.

Example:
```python
def init_left_sidebar(self):
    """
    Initialize the left sidebar with conversation navigation and management controls.

    TODO: This is currently a mock interface; multiple conversations are not implemented.
    """
```

### Grammatical Conventions

#### Tense and Voice Usage
Use imperative mood for function descriptions ("Add a message", "Initialize a new object"). Use present tense for class and variable descriptions ("Represents a message", "The content of the message").

#### Sentence Structure
Use complete sentences in docstrings and comments. Begin with a capital letter and end with a period. Use fragments only in very brief parameter descriptions when the meaning is clear.

### Word Choice and Terminology

#### Technical Terminology
Use "function" instead of "method" in all documentation. Use "variable" instead of "attribute" for member data. Prefer "object" over "instance" when referring to class instantiations.

#### Grammatical Correctness
"Set up," as an instruction, is two words. "Setup," as a noun, is one word. This distinction is critical in function and variable names; do not conflate the two.
- `set_up_widgets` (not `setup_widgets`) should mean a function that sets up widgets.
- `setup_helper` (not `set_up_helper`) should be an object that assists during the setup process.

#### Consistency Requirements
Maintain consistent terminology throughout the codebase. Use "message" consistently rather than mixing with "msg". Use "conversation" rather than "chat" or "dialogue".

## Code Style

### Language Features

#### Nested Functions
Avoid these generally. Prefer top-level functions unless the nested scope makes the surrounding code cleaner. Usually, it does not.

#### Unnamed Functions, Lambda Closures, and Arrow Functions
Lambda closures, unnamed functions, and arrow functions create increased code complexity and decrease readability. They make debugging more difficult and stack traces hard to read. Therefore, these are all ***expressly forbidden***. Prefer nested or top-level functions for clarity.

### Spacing and Formatting

#### Indentation
Use 4 spaces for indentation. Do not use tabs.

#### Line Spacing
Use two blank lines to separate top-level functions and classes. Use one blank line to separate function definitions within a class.

### Quote Usage

#### String Literals
Use double quotes for string literals consistently throughout the codebase. Use single quotes only when the string contains double quotes to avoid escaping.

### Variable Naming

#### Instance Variables
Use snake_case for instance variable names. Choose descriptive names that clearly indicate the variable's purpose.

Examples:
- `current_conversation`
- `message_id`
- `observers`

#### Local Variables and Module Variables
Use snake_case for local variables. Document their purpose with block comments. Keep names concise but meaningful.

#### Class Variables
Use snake_case for class variables. Document their purpose clearly in the class docstring.

#### Constants
Use UPPER_SNAKE_CASE for constants. Document their purpose with block comments. Keep names concise but meaningful.

### Function Naming
Function names should use verbs that describe the action performed. Use descriptive names over abbreviated ones.

#### Naming Conventions
Use snake_case for function names. Choose descriptive names that clearly indicate the function's action.

Examples:
- `add_message`
- `get_conversation_text`
- `register_observer`

### Class Naming

#### Naming Conventions
Use PascalCase for class names. Choose names that clearly describe what the class represents.

Examples:
- `Message`
- `Conversation`
- `ConversationManager`
- `ConversationObserver`

### Import Organization

#### Import Grouping
Group imports in the following order:
1. Standard library imports
2. Third-party library imports
3. Local application imports

Separate import groups with blank lines.

Example:
```python
from abc import ABC, abstractmethod

import wx
import wx.lib.expando as expando

from promptconstruct.client.conversation import Conversation
from promptconstruct.utils import print_exception_trace
```

### Code Organization

#### Function Order
Organize functions logically within classes. Place `__init__` first, followed by initialization helper functions (e.g., `init_content_panel`, `init_left_sidebar`), then other public functions, and finally private functions.

#### Class Structure
Structure classes with the following order:
1. Class docstring
2. Class variables (if any)
3. `__init__` function
4. Public functions
5. Private functions (prefixed with underscore)

### Type Hinting
ALWAYS use type hinting for all function parameters and return values.

## Language Features

### Function Definition Style

#### Function Signatures
Keep function signatures readable. For functions with many parameters, break the signature across multiple lines when it improves readability. Use evenly distributed groups of three or four parameters per line, keeping the per-line length below 80 characters.

### Class Structure

#### Abstract Base Classes
Use Python's `abc` module for abstract base classes. All abstract functions must be decorated with `@abstractmethod`. Prefer ellipsis (`...`) over `pass` for abstract function bodies to indicate that implementation is expected.

Example:
```python
from abc import ABC, abstractmethod

class ConversationObserver(ABC):
    @abstractmethod
    def on_message_added(self, message, index):
        """Called when a message is added to the conversation."""
        ...
```

### Error Handling

#### Exception Usage
Let built-in Python exceptions propagate naturally when appropriate (e.g., `IndexError` for out-of-range access). Document expected exceptions in function docstrings using `:raises:` directives.

## File Organization

### Module Organization
Organize code into logical modules:
- `client/` - UI and presentation logic
- `client/ui/` - Reusable UI components
- Core business logic at the package root
- Utilities in `utils.py`

### File Naming
Use snake_case for Python file names. Choose descriptive names that clearly indicate the module's purpose.

Examples:
- `conversation.py`
- `conversation_manager.py`
- `conversation_panel.py`