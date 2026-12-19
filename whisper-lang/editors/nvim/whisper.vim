" Vim/Neovim syntax file for Whisper (.wh)
" Language: Whisper
" Maintainer: Whisper Lang Team

if exists("b:current_syntax")
  finish
endif

" Comments
syn match whisperLineComment "//.*$" contains=@Spell
syn region whisperBlockComment start="/\*" end="\*/" contains=@Spell

" Strings & characters
syn region whisperString start=+"+ skip=+\\\\\|\\"+ end=+"+ contains=whisperEscape
syn match whisperEscape contained "\\[nrt\\\"'0]"

" Numbers
syn match whisperNumber "\<\d\+\(\.\d\+\)\?\>"

" Booleans & null
syn keyword whisperBoolean true false null

" Keywords
syn keyword whisperKeyword fn let const type struct enum impl trait pub return if else while for in match break continue import export async await try catch throw

" Built-in types
syn keyword whisperType int float str bool void list map set

" Decorators / macros (@derive, etc.)
syn match whisperDecorator "@[A-Za-z_]\w*"

" Highlight links
hi def link whisperLineComment Comment
hi def link whisperBlockComment Comment
hi def link whisperString String
hi def link whisperEscape SpecialChar
hi def link whisperNumber Number
hi def link whisperBoolean Boolean
hi def link whisperKeyword Keyword
hi def link whisperType Type
hi def link whisperDecorator PreProc

let b:current_syntax = "whisper"
