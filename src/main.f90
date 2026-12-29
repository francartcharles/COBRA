!> Cobra: explicit finite element solver for fast dynamics.
!> Usage: cobra <input.bin> [output_directory]
program cobra_main
   use cobra_kinds
   use cobra_model
   use cobra_io
   use cobra_solver
   implicit none
   type(model_t), target :: m
   character(len=1024) :: fin, outdir
   integer :: nargs

   nargs = command_argument_count()
   if (nargs < 1) then
      write(*, '(a)') 'Usage: cobra <input.bin> [output_directory]'
      stop 1
   end if
   call get_command_argument(1, fin)
   outdir = '.'
   if (nargs >= 2) call get_command_argument(2, outdir)

   write(*, '(a)') 'Cobra - explicit solver'
   write(*, '(a)') '  reading '//trim(fin)
   call read_input(trim(fin), m)
   write(*, '(a,i0,a,i0,a,i0,a)') '  ', m%nnode, ' nodes, ', m%nelem, ' elements, ', m%nbc, ' BCs'
   call setup_model(m)
   call run_simulation(m, trim(outdir))
end program cobra_main
